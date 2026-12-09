<!-- status: measured
conclusion: Roofline of the r73 critical path; its kernel plan was worked through in r75–r77 until the plateau rule was met.
link: ../../benchmarks/reports/r75-kernel-levers-20261207.md
-->
# Kernel roofline of the r73 critical path, and what is left before the plateau (2026-12-07)

CPU-only analysis and design. No GPU, container or harness was touched. Branch `docs/kernel-roofline-r73` from `main` `6f26940` (production r73: C1 404k 22.48 ms per step, 282 tok/s; C6 404k `forward_ms` 52.16) with `experiment/r73-followups` merged for the fixed `nsys_idle_ledger.py`, which now resolves the upload-stream steps.

**Inputs.**
- The r73 light-nsys SQLite exports in `/tmp/r73-nsys` (read-only). The production arm is XAB = XA + XB2. It has no capture of its own, so this study uses:
  - **GXB2-c6** (91 steps, 65.90 ms traced) and **GXB2-c1** (104 steps, 24.60 ms traced), now fully resolved;
  - GXALL-c1/c6 (XAB + split argmax) as the cross-check.
- Ledgers: `nsys_idle_ledger.py --layers --pairs --json` (outputs in `/tmp/kroof/`).
- Two new read-only helpers, committed here:
  - `benchmarks/harness/analysis/nsys_path_families.py` groups the on-path `kernels_by_phase_name` into the families below. The families sum exactly to the ledger's "kernels on the path".
  - `nsys_phase_shapes.py` gives per-(device, NVTX range, kernel, grid) launches per step and µs per launch. This is how the launch shapes are mapped to matrices: for `mx_project`, grid.x = rows/64 and grid.z = split-K; for the expert `project`, grid.y = the padded job bound.
- Reports and docs: r73, r71, r3-kernels, idle-attribution, r4-6 / r4-6b, c1-next-levers, r4-10 stage 0, owner-phase-kernels, roofline.md, `hardware-600w.json`, `experiment-ledger.md` (round 31 and the GEMV bench rows), engine.md.
- Code: `native/{moe,dense,mxfp8.cuh,attention_fast.cuh,attention_score.cuh,attention_index.cuh,residual}.cu`.
- Model shapes: the pack's `config.json` (hidden 5,120, 64 heads × 512, q_lora 1,280, o_lora 1,024 in 8 groups, 384 experts top-6 of 2,304, index 32 heads × 128 with top-512, vocab 129,280).

**Peaks used.**
- **DRAM:** 1,702 GB/s (copy probe, 600 W). The study's "80 % of roofline" is **1,362 GB/s**.
- **Practical peaks from earlier measurements:**
  - EXL3 expert GEMV standalone: 1.42 TB/s (round 31; `experiment-ledger.md:853`). k-tile load-ahead was flat there.
  - MXFP8 dense GEMV standalone: 0.9–1.3 TB/s on ≥ 20 MB shapes, with 2- and 4-deep prefetch ±3 % (`:795`).
  - In production the vocabulary head reaches 1.40 TB/s (82 %).
- **Tensor:** 381–415 TFLOP/s BF16 and 702–779 FP8 (cuBLAS 4k/8k GEMMs, `hardware-600w.json`). "Practical" here = 400 BF16.

All "traced" figures are light-nsys. The traced/untraced conversion used for expected gains is **0.85**, the R3-4 conversion of owner-chain kernel time (0.83–0.88).

## 0. Answers in brief

1. **Most of the critical path is now kernels:** C6 58.61 of 65.90 ms traced, C1 21.00 of 24.60.
   - Of that, **5.76 / 1.95 ms are flag-wait spinners** (`hop_poll_kernel`: the owner waiting for the peer's chain) and **1.53 / 0.43 ms are SM push wires**. The push wires are at the PCIe link roofline: 2.4 MB in 41.6 µs = 58 GB/s against the 54 GB/s measured one way.
   - So **51.3 / 18.6 ms is real compute on the path**.
2. **Three families are near their practical peak and have little kernel headroom:**
   - the expert pass: C6 1.32 TB/s = 93 % of the 1.42 standalone peak; C1 1.19 = 84 %;
   - the C1 vocabulary head: 1.40 TB/s;
   - the C1 dense GEMVs: 1.16 TB/s against a standalone 0.9–1.3.

   The expert pass is 32 % of the C6 path and 25 % of C1, and its lever is bytes (distinct experts), not the kernel. Kernel-side, only its padded empty CTAs remain: +2–6 % measured in round 31, today 4.3–4.8× padding.
3. **The headroom is in kernels at 5–40 % of any roofline. They are latency-, LSU- or L2-bound, not DRAM-bound:**
   - **the attention core:** 5.5 % of BF16 tensor peak and 6 % of DRAM. `fast_qk_g` reconverts FP32 q to BF16 for every MMA; `fast_pv_g` loads V as strided 2-byte scalars; `fast_keys_g` runs one 256-thread CTA per gathered key;
   - **the indexer top-k selection:** ~10 kernels of 1–8 CTAs per session per index layer, 48 serial passes per C6 step;
   - **`expand_prepare`:** 13–15.5 µs whatever the row count, from 4 to 37 rows. 20 load→store iterations are serialized because `h`/`x` may alias;
   - **the router `stable_dot`:** 37 µs at C6. Every expert row re-reads the FP32 activations: 291 MB of L2 traffic for a 7.9 MB weight;
   - **the C6 4-tile dense projections:** 0.65 TB/s, the R3-2 lever;
   - `route_topk`;
   - the C6 vocabulary and drafter heads: 0.37 and 0.23 of DRAM.
4. **Top-8 headroom** (§2, C6 + 2.67 × C1 traced ms, at each family's realistic target): attention core 7.3, indexer top-k select 4.1, owner dense projections 3.5, `expand_prepare` 3.2, indexer score 2.9, small FP32 dots (router + HC) 2.7, q/kv prep 1.6, expert pass (grid only) 1.3. **Every one has a bit-exact mechanism.**
5. **The plateau has not been reached:**
   - **C1:** the realistic kernel floor is **~18.0 ms** against 22.48 (~353 tok/s against 282). The 80 %-roofline floor is ~16.9 ms. The C1 step becomes host-bound near there: 3,777 launches per step, ~15.6 ms of traced host busy time.
   - **C6:** the realistic `forward_ms` floor is **~38 ms** against 52.16 (~565 tok/s against 421); the 80 % floor is ~36 ms.
   - **Declare done** when the next lever's expected gain is < 0.3 ms at C1 and < 1 ms at C6, or when host-on-path at C1 exceeds the remaining kernel headroom. Neither holds today.
6. **Ranked plan (§4):**
   1. re-screen R3-2 (`WW_VERIFY_MX_TILES_UPTO`), now that the C6 path is kernel-bound: a flag, no code;
   2. `expand_prepare` load hoisting;
   3. attention core stage A;
   4. a weight-stationary `stable_dot` + `route_topk` preload;
   5. a batched, fused indexer top-k.

   If all five land: **C1 −2.2 ms (~20.3 ms, ~313 tok/s), C6 forward −8.8 ms** (untraced). Likelihood-weighted: −1.3 / −5.0. One ncu session (§4.6) gates items 2–5.

## 1. Per-kernel-family ledger of the critical path

**Columns.**
- **On-path ms:** from `nsys_path_families.py` on GXB2 (C6 / C1).
- **µs/launch:** the dominant production shapes (`nsys_phase_shapes.py`).
- **Bytes:** derived from the shapes.
- **Achieved:** bytes ÷ kernel time, as a fraction of 1,702 GB/s, or FLOP/s as a fraction of 400 TFLOP/s BF16.
- **Bound:** BW = bandwidth, MLP = memory-level parallelism, L2/LSU, LAT = latency (tiny grids, dependent loads), LNK = PCIe link, WAIT = not compute.

**Checking the expert bytes.**
- **The expert size is verified from the pack:** `moe.cu` `EXPERT = 3 × (5120·2304·3/8 + (5120+2304)·2) = 13,315,584 B`, and the nsys P2P/H2D expert copies are exactly 13,315,584 B.
- **Distinct experts per layer** (r4-10 stage 0, `WW_MOE_STATS` counters): C6 full-load passes 91.7 at 38.3 rows; C1 25.5 at 7.8 rows and 27.1 at 8 rows, taken as **27.5 ± 1.5** at today's 8.29 verification rows.
- **The parity split** (`static-expert-placement.md`) puts half on each GPU: **45.9 (C6) and 13.75 (C1) per device per layer**, i.e. 611 MB and 183 MB per device per layer.

| # | Family (kernels) | On-path ms C6 / C1 | Launches/step per device | µs/launch C6 / C1 | Bytes per launch (or FLOP) | Achieved C6 / C1 | Bound |
|---|---|---:|---|---|---|---|---|
| 1 | **Expert pass** `project` (gate+up paired, down), EXL3 3-bit | **18.82 / 5.25** | 41 + 41 | gate/up 292.6, down 169.4 / 100.0, 54.4 | C6: 406 + 203 MB; C1: 122 + 61 MB | **0.78 / 0.70** (1.32 / 1.19 TB/s; standalone peak 1.42 = 0.83) | BW (C6), BW + padding (C1). Grid.y is the padded bound rows×6: 222 at C6 for ~46 real jobs, 60 at C1 for ~14; the empty CTAs exit at once (+2–6 % measured, round 31) |
| 2 | Expert epilogues (`prepare_down`, `rotate_output`, `rotate_input`, `build_decode_descriptors_fast`, `scatter_peer`, `finish`) | 1.83 / 0.68 | ~6 per layer | 18.9 / 7.4 / 4.1 / 9.5 (C6); 6.9 / 2.7 / 2.0 / 3.9 (C1) | split-K = 8 partials: C6 ~69 MB per layer (L2-resident), C1 ~19 MB | L2 ~1 TB/s | LAT / L2 |
| 3 | **Owner dense projections** `mx_project` + `prepare` + `mx_sum` (wq_a, wkv, wq_b½, wo_a, wo_b½, index wq_b) | **6.20 / 3.42** | ~5.4 projections per layer, ×3 launches | wq_b½ 41.3, wo_b½ 37.9, wo_a 37.6, wq_a 13.0, wkv 4.9 / 21.0, 19.7, 23.9, 7.2, 3.3 | 88.4 MB per owner layer (FP8 + scales) | **0.38 / 0.68** (0.65 / 1.16 TB/s) | C6: 4-token-tile policy, latency per CTA (R3-2: one tile 41 → 21.6 µs); C1: near the standalone GEMV peak, ~3 µs fixed cost per launch |
| 4 | **Attention core** `fast_keys_g`, `fast_qk_g`, `fast_softmax_g`, `fast_pv_g` | **5.67 / 1.68** | 20 each | 28.6 / 61.6 / 7.0 / 43.2 (37 rows); 8.0 / 23.3 / 3.1 / 12.9 (10 rows) | DRAM: 640 × 584 B gathered per row (13.8 MB C6, 3.7 MB C1) + window ring; 84 MFLOP per row (3.1 / 0.84 GFLOP) | **DRAM 0.06; tensor 0.055** (22 / 18 TFLOP/s) | **LSU/LAT:** q FP32 → BF16 reconverted per MMA (8 scalar loads per MMA), V loaded as strided 2-byte scalars, 1 CTA per (key, row) gather, 4 head groups re-gather keys from L2 |
| 5 | **Indexer score** `score_mma_keys` (mode 2; R3-4 mode 5 is pending clearance) | **3.48 / 0.76** | C6 18 + 34, C1 3 + 6 | 202k × 8 rows 127.6, 404k × 5 167.6 / 202k × 10 154.8, 404k × 5 160 | 202k × 8: 13.2 GFLOP; 26.7 MB of keys re-read per row (213 MB of L2 traffic) | **tensor 0.26 / 0.27** (104 / 107 TFLOP/s); mode 5: 0.41 | MMA + epilogue (64 shuffles + 96 FP32 ops per 16-key tile per row against 32 MMAs) |
| 6 | **Indexer top-k select** (`sample_threshold`, `collect_above_threshold`, CUB `DeviceTopK*` ×3, `finish_compact_top`, `merge_thresholds`, `chronological_ids`, `index_ids`, `materialize_rescue_ranks`, `select_tile`) | **2.94 / 0.58** | **C6: 48 passes per step (8 index layers × 6 sessions, launched per session); C1: 8** | ~61 µs per pass C6, ~72 C1 (sample 15–17, finish 12.4, merge 9.4, chrono 3.8–4.6, CUB 3 × 0.6–2.4, …) | L2-resident 8-byte rank keys | n/a | **LAT:** grids of 1–8 CTAs, ~10 dependent launches per pass |
| 7 | q/kv prep (`normalize_rows`, `transform_heads`, `hop_interleave_split`, `window_rows`, compressor) | 1.17 / 0.74 | ~8 per layer | 2.4–6.4, 1.6–4.5, ~1 | KB-scale | n/a | LAT (1 block per row) |
| 8 | **Router** `stable_dot` (FP32 384 × 5,120, T = 4 tokens per CTA, 5 splits) | **1.47 / 0.50** | 20 | **36.9** (y = 10) / 13.7 (y = 3) | 7.86 MB of weight; **x re-read per expert row: 291 MB (C6) of L1/L2 traffic** | **DRAM 0.125 / 0.34** | **L2/LSU** (x traffic = rows × batch × cols × 4 B, independent of T, which is why `WW_DOT_TILE` was flat) |
| 9 | Shared expert (w1, w3, w2 `mx_project` + sums + `shared_swiglu`) | 1.75 / 1.36 | 3 projections per layer | 20.8, 20.8, 17.9 / 10.2, 10.2, 10.0 | 36.5 MB per layer | 0.36 / 0.70 | C6: 4-tile policy; C1 near peak, 3 launches |
| 10 | `route_topk_kernel` | 0.46 / 0.41 | 20 | 11.5 / 10.6 | 1.5 KB per token | n/a | **LAT:** 12 dependent `row[e]` loads per lane inside a data-dependent insertion loop; `tc/ts/te` dynamically indexed, so they live in local memory |
| 11 | **`expand_prepare`** (fused residual expand + RMS prepare, 1 CTA of 256 per row) | **1.17 / 1.05** | 38 | **15.5 / 14.2; 13.1 at 4 rows** | ~200 KB per row (h 80 + 80, x, out) | 0.28 / 0.08 | **LAT:** time is flat in rows. `h` is stored inside the j loop and `h`/`x` lack `__restrict__`, so each of the 20 iterations waits a full load latency (~0.7 µs) |
| 12 | Small FP32 dots + HC mix (`stable_dot` HC 24 × 20,480 and compressor 512 × 5,120, `apply`, `hc_proj_parts`, `mix_update`) | 0.76 / 0.30 | ~3 per layer | HC 14–16 / 6.5 | HC 2 MB of weight, 73 MB of x traffic at C6 | low | L2/LSU (same as #8) |
| 13 | Tail: target + drafter heads and drafter dense (`mx_project`) | 2.10 / 0.77 | heads 1 + 1 per device | **target head 520 (4 tiles, y = 2), drafter head 845 (1 tile, y = 6)** / 237–265 | 331 MB per head half | C6 0.37 / **0.23**; C1 0.82 | C6: the head weight is re-read per token-tile CTA wave (6,060 CTAs > 2,256 resident); C1 at peak |
| 14 | Tail: drafter experts (`project`, one job per launch `g36x1x16`) | 0.95 / 0.51 | ~8 | 12.8–13.2 | 8.85 MB per gate/up | 0.39 | MLP/LAT (1-job grids) |
| 15 | Tail: drafter `attend`, `markov_parts`, sampling, other | 2.55 / 0.61 | | attend 47.5, markov 13.4 | unknown | | LAT, sequential by construction (Markov) |
| 16 | **Flag waits** `hop_poll_kernel` (attn 2.60 / 0.72, res_launch 2.77 / 1.17, tail, expand) | 5.76 / 1.95 | | | | | WAIT: shrinks only with the peer chain (TP halves, peer expert pass) |
| 17 | SM push wires `hop_push_kernel` | 1.53 / 0.43 | | 41.6 (2.4 MB) | | 58 GB/s | LNK (at the PCIe roofline) |
| | **Sum = kernels on the path** | **58.61 / 21.00** | | | | | |

**Cross-checks.**
- GXALL-c6 gives the same families within 0.1 ms, except the shared expert at 2.75 (on the path in more layers). GXALL-c1 is within 0.05 ms.
- The r73 report's "expert pass 20.2 ms" at C6 = #1 + #2 = 20.65. "Owner attention + indexer 13.0" ≈ #4 + #5 + #6 + #7 = 13.26.
- The r4-6b per-launch attention core at 10 rows (47.1 µs: keys 7.8, qk 23.3, softmax 3.1, pv 12.9) matches #4.

**Not covered here.** The expert pass's ~1 % C6 / 3 % C1 of on-path expert fetch copies, and the drafter experts' bytes (no `WW_MOE_STATS` for the drafter).

## 2. Headroom ranking

**Headroom = on-path ms × (1 − achieved / target).**
- **The target is 80 % of DRAM roofline** for bandwidth families, capped at the measured practical peak:
  - experts: 1.42 TB/s = 0.83;
  - dense GEMVs: ~1.25–1.3 TB/s ≈ 0.75 at C1 sizes.
- **For latency-bound families** the target is a stated per-launch latency floor, because a roofline fraction means nothing there.
- **"Weighted" = C6 + 2.67 × C1** (traced ms), as in round 4.

| Rank | Family | C6 headroom ms | C1 headroom ms | Weighted | Mechanism that gets there | Exact? |
|---:|---|---:|---:|---:|---|---|
| 1 | **Attention core** (#4) | **4.25** (to ~35 µs per layer; 80 %-roofline floor ~20 µs = 4.86) | **1.15** (to ~15 µs per layer; floor ~8 µs = 1.40) | **7.3** | **Stage A** (exact, kernel-local):<br>• `fast_qk_g`: q converted to BF16 once per CTA into shared memory; 16-byte key loads (or `ldmatrix`).<br>• `fast_pv_g`: V tile staged in shared memory and read with `ldmatrix.trans` instead of strided 2-byte scalars.<br>• `fast_keys_g`: one CTA per (row, 64 keys) with vector loads instead of 23,680 one-key CTAs.<br>• One CTA computes all 64 heads of its key tile, so keys are gathered once per row, not once per 16-head group. Each head keeps its MMA lane (head mod 16).<br>**Stage B:** fuse qk → softmax → pv per (row, head group), scores in shared FP32, keeping `fast_softmax_g`'s 256-thread mapping and reduction order | **Stage A bit-exact** (same BF16 RN conversions, same MMA per (head lane, key), same k order). **Stage B exact only** if the softmax max/exp/divisor order is reproduced. An online (FlashMLA-style) softmax is a class change |
| 2 | **Indexer top-k select** (#6) | **2.78** (48 passes × 61 µs → 8 layer passes × ~20 µs) | **0.48** (8 × 72 → 8 × ~12) | **4.1** | (a) Launch the existing kernels once per index layer over all sessions' rows (the kernels already index rows by grid.y; FastTok-style descriptors for per-session width/pos); (b) then replace sample → collect → 3 × CUB → finish → merge with a per-row one-pass radix select over the L2-resident 64-bit rank keys (2 launches) | **Exact.** The rank keys encode a total order (`total_cmp` score, then the earlier index, `attention_index.cuh:1`), so any exact top-512 yields the same set; `chronological_ids` then orders it |
| 3 | **Owner dense projections** (#3) | **2.7** (R3-2 one-tile: owner 5.19 → 3.72 measured, plus the peer halves −1.37, plus fewer launches) | **0.3** (fewer launches: wq_a + wkv share x, one `prepare`; GEMV itself at peak) | **3.5** | **C6:** `WW_VERIFY_MX_TILES_UPTO=40/48` (built, merged default-off). **C1:** grouped launch of wq_a + wkv (+ index wq_b) on one input; `prepare` folded into the previous kernel's output. Prefetch/k-split variants were already flat (`:795`) | **Exact** (R3-2 identity test bit-for-bit; one launch over a block-diagonal row range keeps each row's K partition) |
| 4 | **`expand_prepare`** (#11) | **0.94** (15.5 → ~4 µs) | **0.83** (14.2 → ~3 µs) | **3.2** | `__restrict__` on `h`/`x`/`norm`/`out`, and/or an explicit register preload of the 20 × 5 inputs before any store. Optional later: 4 CTAs per row with a cluster (DSMEM) combine in warp order | **Exact.** The preload changes only load scheduling. A multi-CTA split is exact only if the per-thread `d = tid + j·256` mapping and the warp-order energy sum are kept |
| 5 | **Indexer score** (#5) | **1.9** (mode 5: 3.35 → 2.20 measured; then a cheaper epilogue) | **0.39** (0.24 mode 5 + 0.15) | **2.9** | R3-4 mode 3 (clearance running). Then an epilogue that runs the same per-key `fmaf` chain over h = 0..31 as a 4-lane relay inside each quad (16 shuffles per tile instead of 64) | **Exact** (same MMA and the same FP32 chain order). FP8 `m16n8k32` (modes 3/4 FP8) is a class change |
| 6 | **Small FP32 dots: router + HC/compressor** (#8 + #12) | **1.59** (router 36.9 → ~7 µs; HC −0.4) | **0.41** (13.7 → ~6; HC −0.12) | **2.7** | **Weight-stationary `stable_dot`:** a CTA owns R rows (16 router rows, all 24 HC rows) and all tokens; x chunks are staged in shared memory once instead of once per row, and the weights are read once. Each output keeps its virtual-thread order: `fmaf` over j = start + tid + 128·i in i order, then the shfl-down tree, then `(p0+p1)+(p2+p3)`, then `mx_sum` over splits in order | **Exact** by construction (the comment's own "splits and FP32 reduction order depend only on K") |
| 7 | q/kv prep (#7) | 0.5 | 0.4 | 1.6 | Fuse `normalize_rows` + `transform_heads` (+ interleave) into one launch per row, at ≥ 4 CTAs per row | Exact if the RMS reduction tree is kept |
| 8 | **Expert pass, grid only** (#1) | **0.6** (C6 0.78 → ~0.81) | **0.25** | **1.3** | Device-side job count: the CTA loops `for (j = blockIdx.y; j < count; j += gridDim.y)` with gridDim.y sized to the real bound per device (≈ distinct ÷ 2 + margin from the router's counts), instead of rows × 6. The remaining gap to 0.83 is in-process L2/copy interference. **The lever is bytes:** 91.7 distinct per C6 layer = 48.8 GB per step | **Exact** (the job → CTA mapping does not change any job's arithmetic) |
| (9) | C6 heads (#13) | 0.75 | 0.05 | 0.9 | `mx_project<…, TokenTiles = 8>` for the vocabulary head (`dense_mx_tiles` rows 33–64) and `head_row_tiles` for the drafter head (today 1 tile, y = 6): one weight pass per CTA wave | Exact ("each token retains the same MMA instruction sequence and split-K reduction order", `mxfp8.cuh:32`) |
| (10) | `route_topk` (#10) | 0.34 | 0.29 (host-paced at C1: ×0.5) | 1.1 | Load the 12 logits + biases per lane into registers up front, with an unrolled insertion over registers (no local memory) | Exact (same insertion order, same shuffle merge) |
| (11) | Drafter experts grouped (#14) | 0.49 | 0.26 | 1.2 | The drafter's experts in one grouped launch per MTP layer (target `pd_*` descriptors) instead of one job per launch | Exact (per-job arithmetic unchanged) |
| (12) | Expert epilogues (#2) | 0.5 | 0.2 | 1.0 | `rotate_input` into `build`; `rotate_output` + `scatter_peer` | Exact if the per-element op order is kept |

**Near or at peak (excluded):** C1 vocabulary head (0.82), C1 dense GEMV per launch, the SM push wires (link), flag waits (they follow the peer chain).

**Summed headroom (realistic targets, all 12 rows):** **C6 ≈ 17.3 ms, C1 ≈ 5.0 ms traced on the path.** On top of that, flag-wait shrinkage is ~1.0 at C6 (the peer TP halves shrink with R3-2) and ~0.3 at C1.

**At the 80 %-roofline floor of every family:** C6 ≈ 19.0 + 1.3, C1 ≈ 6.2 + 0.4.

## 3. Exactness per proposal

| Proposal | Class | Why, and what proves it |
|---|---|---|
| R3-2 one-tile policy (`WW_VERIFY_MX_TILES_UPTO`) | **Bit-exact** | Separate accumulators per token tile, same MMA sequence and split-K order. `cuda_verification_tiles_are_bit_identical_on_decode_shapes` passed. R3-2 hashes identical in every phase |
| `expand_prepare` preload / `__restrict__` | **Bit-exact** | Load scheduling only. New ignored GPU test: old kernel against new on random h / x / mix, rows 1–48, `ParallelRms` 0/1, remote null / non-null, compared bit for bit |
| Attention core stage A | **Bit-exact** | Same BF16 RN of q, same key and value bits into the same `mma.sync` per (head lane = head mod 16, key), same d order; scores keep `c·rsqrtf(dim)`. Test: 64-head grouped launch on 404k-like descriptors (1 / 8 / 10 / 37 / 48 rows, 6 sessions), canary tail, against today's kernels |
| Attention core stage B (fusion) | Bit-exact **only** with the same softmax order | `fast_softmax_g`'s prefix-max chain, `expf` per element, BF16 probs, and the thread-strided + warp-tree + ordered divisor sum are reproduced inside the fused CTA (256-thread phase). **An online softmax is an output-class change** (quality probe) |
| Batched / fused indexer top-k | **Bit-exact** (set and order) | Total-order rank keys; chronological sort afterwards. Test: random scores with ties, −inf, NaN and masked zeros, widths 202k / 404k, 1–10 rows × 6 sessions; ids identical |
| Scorer quad-relay epilogue | **Bit-exact** | The same `fmaf(max(0, dot·scale), w_h, score)` chain h = 0..31 from 0, moved across the quad by shuffles |
| Weight-stationary `stable_dot` | **Bit-exact** | Per (row, token): the same virtual-thread `fmaf` sequence, shfl-down tree, 4-warp combine and split order. Test: rows 24 / 384 / 512, cols 5,120 / 20,480, batch 1–64, W FP32 / BF16, against `stable_dot<…,T=4>` |
| `route_topk` register preload | **Bit-exact** | Same per-lane insertion over e = lane + 32·i in i order, same warp merge. Test: random logits with exact ties across lanes |
| Expert grid compaction | **Bit-exact** | Only the job → CTA mapping changes |
| Head `TokenTiles = 8` | **Bit-exact** | Extend `packed_dense_matches_mxfp8_and_is_batch_invariant` to tiles 8 |
| Split-K reduction for experts (8 → 4), dense `mx_splits` change, FP8 index scorer, BF16 q wire, online softmax | **Output-class change** | Quality probe needed (GSM8K-200 ≥ 197, HumanEval-164 ≥ 159 item-identical, needles 5/5, two-boot hash stability). Not proposed |

## 4. Ranked plan

**Score = (C6 forward ms + 2.67 × C1 step ms) × likelihood ÷ days.** Expected values are untraced: traced path gain × 0.85, and × 0.5 for C1 MoE-entry items, which c1-next-levers §3.2 showed to be host-paced at C1.

| # | Item | C6 ms | C1 ms | P | Days | Score |
|---:|---|---:|---:|---:|---:|---:|
| 1 | **R3-2 re-screen** `WW_VERIFY_MX_TILES_UPTO=40` / `48` (flag exists) | −1.3 | 0 | 0.6 | 0.3 | **2.6** |
| 2 | **`expand_prepare` load hoisting** | −0.8 | −0.7 | 0.7 | 1 | **1.9** |
| 3 | **Attention core stage A** | −2.7 | −0.75 | 0.6 | 3 | **0.94** |
| 4 | **MoE-entry latency kernels:** weight-stationary `stable_dot` (router + HC) + `route_topk` preload | −1.6 | −0.35 | 0.55 | 2.2 | **0.63** |
| 5 | **Indexer top-k batched (a), then fused (b)** | −2.4 | −0.4 | 0.5 | 3 | **0.58** |
| 6 | Expert grid compaction | −0.5 | −0.2 | 0.5 | 1 | 0.52 |
| 7 | Head `TokenTiles = 8` (target + drafter) | −0.6 | −0.03 | 0.6 | 1 | 0.41 |
| 8 | Scorer epilogue (after R3-4 mode 3 clears) | −0.5 | −0.12 | 0.4 | 1.5 | 0.22 |

If they land at their expected size, the **top 5 together** come to **C6 forward −8.8 ms (~52 → ~43) and C1 −2.2 ms (~22.5 → ~20.3, ~313 tok/s)**. Weighted by likelihood that is −5.0 / −1.3; all eight items, if they land, give ~−10.4 / −2.6.

**Common protocol** (r73's): one boot per arm, the order **C / X… / D** in one session at 600 W, a fresh prefix tier, `WW_STEP_TIMING=1 WW_MOE_STATS=0`, core dumps and the watchdog on. Workload per boot:
- prime;
- C6 404k (`tools/long_decode.py --clients 6 --output 768 --rounds 2`);
- C1 404k (`--clients 1 --rounds 2`);
- 25k (`tools/edit_scaling.py --clients 6 --waves 2 --vary 7`).

That is **2 samples per measured phase**. Then one light-nsys gate boot per promoted arm (`WW_NVTX=1`, `nsys-light.yml`, 6 s C6 + 2.5 s C1 capture). Its ledger runs `nsys_idle_ledger.py --layers --pairs --json` with `nsys_path_families.py` on the JSON, and the family ms are the gate.

**Gates common to every item:**
- hashes identical in every phase;
- fills ≤ 1.05×;
- Xid unchanged, no core, no fatal line, watchdog silent;
- 25k within the C–D band;
- nothing else on the path worse by > 0.2 ms (C6) or 0.05 ms (C1).

### 4.1 R3-2 re-screen

**Why again.** R3-2 cut owner `mx_project` 5.19 → 3.72 ms and peer 3.04 → 1.67 per C6 step. At r68c the step did not move: the step was held by host work and the per-layer route read-back. r73 removed both (XA host −1.57 ms on the C6 path; XB2 route read-back pairs 0.29 → 0). GXB2-c6 now has `owner attn | mx_project` at 5.09 ms **on the path**, with the shared expert's `mx_project` (also verification, also 4 tiles: 20.8 µs against ~10.5 at one tile) at 1.40.

**Arms.** C / X40 (`UPTO=40`) / X48 (`UPTO=48`) / D. 40 avoids the measured `wo_a` regression at 41–42 rows (40.4 against 37.8 µs).

**ncu first:** optional. The kernel numbers already exist.

**Gates:**
- C6 `forward_ms` ≤ min(C, D) − 0.8;
- C1 within ±0.1 (rows < 32, inert);
- nsys GX: `owner attn | mx_project` 5.09 → ≤ 3.9 ms, `owner moe_entry | mx_project` 1.40 → ≤ 0.9, attn flag wait 2.60 → ≤ 2.2.

### 4.2 `expand_prepare` load hoisting

**Build** (0.5 d):
- `__restrict__` on `expand_prepare`'s pointers (and on `expand` / `prepare` in `residual.cu`, which follow the same pattern);
- or, if the compiler still serializes, an explicit loop that loads x and the 4 channels for all 20 j into registers before the first `sth`. Register pressure: today r96. If it spills, split it into two halves of 10.

**Test:** the new bit-for-bit test (§3).

**ncu first:**
- `smsp__pcsamp_warps_issue_stalled_long_scoreboard` share;
- `smsp__issue_active.avg.pct_of_peak_sustained_active`;
- `dram__bytes_read.sum` / `lts__t_bytes.sum`;
- `gpu__time_duration`;
- SASS (SourceCounters) to confirm one LDG → STG round trip per iteration.

**Arms:** C / X / D.

**Gates:**
- C1 step ≤ min(C, D) − 0.4 ms;
- C6 `forward_ms` −0.5;
- nsys: `expand_prepare` ≤ 5 µs per launch at 10 and 37 rows; family 1.05 → ≤ 0.3 (C1), 1.17 → ≤ 0.35 (C6).

### 4.3 Attention core stage A

**Build** (2.5 d):
- `fast_qk_g`: a shared q tile (16 heads × 512 BF16 = 16 KB) converted once; 16-byte key fragment loads.
- `fast_pv_g`: V 64 × 64 tiles in shared memory, `ldmatrix.x4.trans` for the B fragments.
- `fast_keys_g`: (row, 64-key) CTAs with 16-byte loads, unpacking in registers.
- Optional: one CTA per (row, 64-key tile) covering all 4 head groups. Keep a separate grid if occupancy drops.

**Tests:** the identity test of §3 plus a poison boot, since there are new scratch layouts.

**ncu first**, per kernel:
- `smsp__pcsamp_warps_issue_stalled_{lg_throttle,long_scoreboard,mio_throttle,short_scoreboard}`;
- `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum` ÷ `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum` (coalescing; pv expected ≫ 4);
- `sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active`;
- `sm__warps_active.avg.pct_of_peak_sustained_active`;
- `lts__t_sector_hit_rate.pct`;
- `dram__bytes_read.sum`.

**Arms:** C / X / D.

**Gates:**
- C1 −0.5 ms, C6 forward −2.0;
- nsys: attention-core family C1 1.68 → ≤ 0.9, C6 5.67 → ≤ 3.0;
- `fast_qk_g` ≤ 10 µs at 10 rows.

### 4.4 MoE-entry latency kernels

**Build** (2 d):
- `stable_dot_ws<W, R, TB>`: R rows per CTA, TB tokens per pass, x chunk (TB × 1,024 FP32) in shared memory, per-virtual-thread accumulators; selected for batch ≥ 8, with the old kernel below that;
- `route_topk_kernel`: register preload.

**Tests:** both of §3.

**ncu first:**
- `stable_dot` (router `g384x10x5`, HC `g24x10x20`): `lts__t_bytes.sum` vs `dram__bytes_read.sum` (expect ~290 MB vs 8 MB), `l1tex__t_sector_hit_rate.pct`, `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active`;
- `route_topk_kernel`: `l1tex__t_bytes_pipe_lsu_mem_local_op_{ld,st}.sum` (local-memory spills), long-scoreboard share.

**Arms:** C / X / D.

**Gates:**
- C6 forward −1.0, C1 flat or better;
- nsys: `owner moe_entry | stable_dot` 1.47 → ≤ 0.4 (C6), `route_topk` ≤ 4 µs, owner-attn `stable_dot` 0.61 → ≤ 0.3.

### 4.5 Indexer top-k

**Build:**
- **Stage (a), 1.5 d:** one launch per kernel per index layer over all sessions' rows, with per-row (width, pos, ratio) descriptors.
- **Stage (b), 1.5 d:** a two-launch radix select:
  - histogram of the top 11 bits of the 64-bit rank per row block;
  - then a select + compact pass;
  - rescue path retained.

**Tests:** §3.

**ncu first** (`sample_threshold`, `finish_compact_top`, `merge_thresholds`, `collect_above_threshold`, the CUB `DeviceTopK*`):
- `launch__grid_size`;
- `sm__cycles_active.avg` ÷ `sm__cycles_elapsed.avg` (SM fill);
- `gpu__time_duration`;
- to confirm they are latency-bound and not L2-bound.

**Arms:** C / Xa / Xb / D.

**Gates:**
- C6 forward −1.5 (Xa) / −2.0 (Xb), C1 −0.25;
- nsys: select family C6 2.94 → ≤ 1.2 (Xa) / ≤ 0.6 (Xb), C1 0.58 → ≤ 0.15; launches per index layer ≤ 12 (Xa) / ≤ 3 (Xb).

### 4.6 One ncu session for the GPU owner

**Setup.**
- Production image, production env, plus:
  - `WW_HOP_FUSION_TIMEOUT_MS=600000`, because kernel replay stalls the peer's pollers. Fusion turns itself off on a timeout, so raise the bound rather than risk it;
  - `WW_NVTX=1`.
- Profiling permission in the container (`NVreg_RestrictProfilingToAdminUsers=0`, or `--cap-add SYS_ADMIN`).
- Workload: one prime (to have 404k sessions), then **one C1 wave** and **one C6 wave**, with the hang watchdog's window extended to the session.
- `--cache-control none --clock-control none`, so that the L2 state (resident partials, q, rank keys) and the 600 W clocks stay as in production.
- **Never include `hop_*` kernels** in the filter.

```bash
ncu --target-processes all --replay-mode kernel --cache-control none --clock-control none \
  -k regex:'^(fast_keys_g|fast_qk_g|fast_softmax_g|fast_pv_g|expand_prepare|stable_dot|route_topk_kernel|score_mma_keys|sample_threshold|finish_compact_top|merge_thresholds|collect_above_threshold|project|mx_project|normalize_rows|prepare_down)$' \
  --launch-skip 30000 --launch-count 400 \
  --section SpeedOfLight --section MemoryWorkloadAnalysis --section Occupancy --section LaunchStats \
  --section WarpStateStats --section SchedulerStats --section SourceCounters \
  --metrics dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,lts__t_sector_hit_rate.pct,\
l1tex__t_sector_hit_rate.pct,l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum,l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum,\
sm__warps_active.avg.pct_of_peak_sustained_active,sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active,\
sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active,smsp__inst_executed_op_shfl.sum,sm__ctas_launched.sum \
  -o /tmp/ncu-r73-<phase>
```

Run it once during the C1 wave and once during the C6 wave (separate `-o`), ~400 kernel launches each (~2–4 min under replay).

**What each item needs from it:**

| Kernel (shape) | Question | Decisive metrics |
|---|---|---|
| `fast_qk_g` (10×4×10, 10×4×37), `fast_pv_g`, `fast_keys_g`, `fast_softmax_g` | LSU- or L2-bound? Coalescing of the V loads? | stall `lg_throttle` / `long_scoreboard` / `mio_throttle`, sectors per request, `hmma` active %, warps active % |
| `expand_prepare` (g10, g37) | Serialized load→store? | `long_scoreboard` share, issue active %, SASS order, bytes |
| `stable_dot` (g384×10×5, g384×3×5, g24×10×20) | x re-read L2 traffic | `lts__t_bytes` vs `dram__bytes_read`, L1 hit %, LSU pipe % |
| `route_topk_kernel` | Local-memory spills? | local ld/st bytes, `long_scoreboard` |
| `score_mma_keys` (791×8, 1581×5) | Tensor or epilogue bound? | `hmma` active %, shfl count, issue active |
| Index select kernels | SM fill / latency | grid size, `sm__cycles_active` ratio, duration |
| `project` (36×60×16 C1, 36×222×16 C6) | Cost of empty CTAs; DRAM % in process | `sm__ctas_launched`, DRAM throughput %, warps active |
| `mx_project` (256×2×1, 40×2×7 at both row classes; 1010×6×1 drafter head) | In-process DRAM % against the standalone 1.2–1.3 TB/s; head re-read factor | `dram__bytes_read` per launch (head: 331 MB × waves?), DRAM %, L2 hit % |

## 5. Plateau statement

| | Current (r73 production) | Realistic kernel floor (§2 targets) | 80 %-roofline floor | Left before the plateau |
|---|---|---|---|---|
| **C1 404k step** | 22.48 ms (282 tok/s) | **~18.0 ms (~353 tok/s)**: traced kernels on the path 21.0 → ~15.7, step 24.6 → ~19.3 | ~16.9 ms (~375 tok/s), **host-capped** | **~20 % (−4.5 ms)** |
| **C6 404k `forward_ms`** | 52.16 ms (421 tok/s with draft 7.2 + finish 1.9) | **~38 ms** (step ~45.7 ms, ~565 tok/s): traced kernels 58.6 → ~40.3, step 65.9 → ~47.6 | ~36 ms (~590 tok/s) | **~28 % (−14.5 ms)** |

**Caveats on the floors.**
- **The C1 host becomes co-critical near ~18 ms.** A C1 step issues **3,777 kernel launches** (94 per layer) and spends 8.5 ms of traced time in `cudaLaunchKernel` alone. The engine thread is busy ~15.6 ms of the 24.6 ms traced step (24.6 − 6.7 `cudaEventSynchronize` − 2.3 synchronous `cudaMemcpy`).
  - Levers that also remove launches are worth more at C1 than their kernel ms suggest: attention fusion (4 → 1–2 per layer), batched index select (~10 → 2 per index layer), the fused q/kv prep.
  - Below ~17 ms only graphs return (L7: device-side hop counters + an HC-tail branch, ~2 weeks).
- **The C6 host has ample slack** (33.4 ms per step in `res_wait`). The C6 floor is GPU-bound. After it, the next C6 ceiling is the **expert bytes**: 48.8 GB per step = 15.0 ms per GPU at 1.62 TB/s, about 37 % of the floor's traced kernel time (~40 ms). It moves only with fewer distinct experts per step, not with kernels.
- **Expert bytes at C1:** 183 MB per device per layer = 5.4 ms per step at 1.36 TB/s, of a ~15.7 ms traced kernel floor.
- **vLLM:** at C1 vLLM runs 272 tok/s (18.4 ms per step), so production already leads. Run the final vLLM comparison after items 1–5 (and graphs, if C1 turns out host-capped), not now.

**Stopping rule.** Declare the kernel optimisation done, and run the final vLLM comparison, when either:
- (a) the best remaining item's expected gain is < 0.3 ms at C1 and < 1 ms at C6 (the noise floors: C–D spread 0.07 ms at C1 and 0.03 ms on C6 `forward_ms`; C6 tok/s ±8 %); or
- (b) a C1 gate capture shows host-on-path above the summed remaining kernel headroom.

Today the remaining realistic headroom is ~5.0 ms traced at C1 and ~17.3 ms at C6, with five exact items worth ≥ 0.5 weighted ms each. **Not at the plateau.**

## 6. Not verified / caveats

- **Distinct experts per device** (45.9 / 13.75) assume an even parity split. The C6 "peer pass ends later" figure is 56 % of layers by 24 µs, so the imbalance is small. With 3,777 launches per C1 step, the per-pass counters would refine #1's bandwidth by ±10 %.
- **The latency floors are estimates, not measurements:** attention 35 / 15 µs per layer, select 20 / 12 µs per layer pass, `expand_prepare` 3–4 µs, router 7 µs. §4.6 is the step that confirms or kills each mechanism before any code is written.
- **The 0.85 conversion** is the R3-4 owner-chain figure. It is lower where the path can switch chains:
  - C1 MoE entry: ×0.5 used;
  - C6 dense: 0.85 is an upper bound, since the r3 R3-2 nsys gate saw GPU time turn into idle when the host held the step. r73 removed that host hold; the re-screen tests it.
- **The expert pass's in-process bandwidth** (1.32 TB/s) against standalone (1.42) is a 7 % gap that may be interference (concurrent copies, L2 pollution) rather than kernel. The ncu DRAM % in process answers it.
- **No drafter byte accounting.** Drafter MoE counters are not in the logs; the drafter rows (#14, #15) are kernel-time estimates only.
- **GXB2 vs production XAB:** production adds XA (host) to XB2. GXALL (XA + XB2 + XC) matches GXB2 within 0.1 ms per family, so the family ms above hold for production.

## MERGE-NOTES (candidate/r75, 2026-12-07)

Base: origin/main `ef25086`. Merge order: `experiment/r73-followups` (567e1d4, already contained in main: no-op), `experiment/expand-prepare-hoist` (1b8466f, fast-forward: it sat directly on main), `experiment/stable-dot-ws` (beca0df), `experiment/attention-core-a` (4752633). All flags default off.

Manual resolutions:

- `benchmarks/harness/gen_override.py` (stable-dot and attention-core merges): `EXTRA` = sorted union, no duplicates. Added `WW_EXPAND_PREPARE_V2`, `WW_ROUTE_TOPK_V2`, `WW_STABLE_DOT_WS`, `WW_FAST_ATTN_V2`. The keys r73 promoted to production defaults (`WW_MEMINFO_CACHE`, `WW_RES_ACQUIRE_LITE`, `WW_UPLOAD_STREAM`) stay removed. `override.yml` regenerated with the script (143 production, 109 experimental; byte-identical on rerun).
- `docs/engine.md` (attention-core merge, auto-merged text): the `WW_FAST_ATTN_V2` row landed between `WW_GROUP_ROT` and `WW_GROUP_WIN`; moved after `WW_GROUP_WIN` so the GROUP_* cluster stays together, and "proven by the ignored GPU test" corrected to "to be proven by". One row per flag (checked).

No other conflicts. Every native/Rust source file in the set is touched by exactly one branch (residual.cu/.rs: expand-prepare; moe.rs, runtime.rs, moe.cu, dense.cu, mxfp8.cuh: stable-dot; attention.cu, attention.rs, attention_fast_v2*: attention-core), and the merged files are identical to the owning branch's version, so no call can have been dropped or duplicated. `tests/run_moe_pressure.sh` gains only the `WW_EXPAND_PREPARE_V2=1 hop-staging-direct` mode; `src/decode_arena_v2.rs`, `tests/moe_pressure.cu` and `native/sample.cu` are untouched by this set.

Checks (CPU only): `cargo test --release --locked --features recipe-prefill,flashinfer-prefill` 286 passed / 83 ignored in the main binary (main: 282 / 79; the set adds 4 CPU + 4 GPU-ignored tests), hop_fusion_stage0 10 passed; warnings 10 bin + 4 test, same text as main. `run_moe_pressure.sh` exit 0, output identical to main's archive. `python3 -m unittest discover -s tests` 38 OK. `tools/check_attention_v2_fragments.py` passes. No `sk-` in the diff outside checklist lines.

Addendum: `experiment/indexer-topk-batch` (a5730f5, same base ef25086), merge commit `a12a642`.

- `benchmarks/harness/gen_override.py`: `EXTRA` sorted union adds `WW_INDEX_SELECT_BATCH`, `WW_INDEX_SELECT_BATCH_MIB`, `WW_INDEX_SELECT_RADIX` (r73-promoted keys stay removed); `override.yml` regenerated (143 production, 112 experimental; byte-identical on rerun). Only textual conflict.
- Auto-merged and checked: `native/attention.cu`, `src/attention.rs` (merged delta over the previous candidate is exactly the topk-batch patch). The fast_group dispatch (`fast_attn_v2() ? 2 : 1` in `ds4_attn_sparse_fast_group`/`_heads`, plus the `_version` test entry) and the split `select_index_data` + `#include "attention_index_batch.cuh"` both survive. `forward_group` was read end to end: the `sel_batch` queue (`set_span`, `discard_span` on request-local errors, `index_batch::run_layer` under the Indexer arena class after `cp_batch` and before `ds4_attn_sparse_fast_group`) sits next to the `cp_batch` path, and the `include!("attention_fast_v2_tests.rs")` line is kept. `docs/engine.md`: the two INDEX_SELECT rows landed by the other index rows, away from the GROUP_* cluster, one row per flag. `nsys_path_families.py`: the `ib_*` select-family names sit next to expand-prepare's `prepare_v2`/`expand_prepare_v2`. `src/decode_arena_v2.rs` and `src/api.rs` are touched only by this branch.
- Checks: CPU suite 296 passed / 85 ignored in the main binary (main 282 / 79), hop_fusion_stage0 10 passed; warnings 10 bin + 4 test, same text as main; `run_moe_pressure.sh` exit 0, output identical to main's; unittest 38 OK; `check_attention_v2_fragments.py` passes; no `sk-` outside checklist lines.

## r75 outcome (2026-12-07)

Items 1–6 of §4 (plus the q/kv prep fusion and the batched split argmax) were measured on the GPUs and all promoted ([r75 report](../../benchmarks/reports/r75-kernel-levers-20261207.md)). Every one is bit-exact: identity tests pass, and the hashes are identical in 36 boots.

- **Together:** C1 404k step 22.31 → 19.52 ms (324.6 tok/s), C6 `forward_ms` 51.24 → 41.29. The individual gains add up.
- **On-path families, C6 traced:**

  | Family | Before | After |
  |---|---:|---:|
  | `expand_prepare` | 1.19 | 0.47 |
  | router `stable_dot` | 1.45 | 0.44 |
  | `route_topk` | 0.45 | 0.09 |
  | attention core | 5.57 | 2.24 |
  | top-k select | 2.86 | 0.69 |
  | expert `project` | 18.38 | 16.84 |
  | q/kv prep | 1.16 | 0.76 |
  | owner attn `mx_project` | 4.90 | 3.58 |

- **Gates missed:**
  - router + HC `stable_dot` (1.07 against ≤ 0.6);
  - `UPTO=48` flag wait (2.50 against ≤ 2.2);
  - split argmax's step-tail host (+0.10 ms).
- **§4.6 ncu session:** only a one-pass metric set works on this process. Multi-pass kernel replay cannot back up ~95 GiB per GPU plus the pinned host pools. Stall reasons were therefore not measured.
- **Plateau:** C1 is now within ~8 % of the ~18 ms floor, with host on the path about equal to the remaining kernel headroom (stopping rule (b)). C6 has ~4.5 ms (untraced) of exact headroom left. The next ranked items are in TODO.md "After r75".
