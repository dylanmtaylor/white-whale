<!-- status: promoted
conclusion: Quad-relay epilogue for the multi-row scorer (`WW_INDEX_SCORE_EPILOGUE=2`); live since r77.
link: ../../benchmarks/reports/r77-warm-kernels-20261207.md
-->
# Quad-relay epilogue for the multi-row indexer scorer (2026-12-07)

Kernel-roofline item #5 ([kernel-roofline-r73 §1 row 5, §2 rank 5](kernel-roofline-r73-2026-12-07.md)): "26 % of tensor peak; heavy shuffle epilogue; fix: R3-4 mode 3, then a cheaper epilogue that keeps the same sum order". R3-4 mode 3 is in production since r74. This is the second half. It is next candidate #4 in the [r75 report](../../benchmarks/reports/r75-kernel-levers-20261207.md) ("scorer epilogue ~0.6 ms" at C6).

CPU-only work: no GPU, container or harness was used. Branch `experiment/scorer-epilogue` from `main` `3731f84` (production r75).

| Flag | Internal mode | What | Default path |
|---|---|---|---|
| `WW_INDEX_SCORE_EPILOGUE=2` | 6 | `score_mma_rows(QuadRelay<true>, …)`: B columns permuted, a 4-stage relay of the FP32 chain across each lane quad | mode 5 (`score_mma_rows(…)`): SASS **byte-identical** to `main` |
| `WW_INDEX_SCORE_EPILOGUE=3` | 7 | `score_mma_rows(QuadRelay<false>, …)`: same relay, mode 5's column layout, 16 stages | same |

Both flags act only where `WW_DECODE_INDEX_MMA=3` already picks mode 5. That means dense decode scans with ≥ 2 rows, ≥ 16,384 keys, and at most `INDEX_CALL_POSITIONS` (`src/attention.rs:2189`, `decode_score_mode`). Everything else is unchanged:
- single rows, gathered candidate rows (layers > 20) and short scans stay on mode 2;
- context-parallel scans map 5/6/7 to mode 2 (`cp_score_mode`);
- prompt modes 0–4 are untouched.

Any other value, or unset, keeps mode 5. Mode 7 exists only as a fallback in case mode 6's one extra hardware assumption fails (see §3).

## 1. The exact score (verified in the source)

Per query row `r`, key `k`, head `h` = 0..31 (`native/attention_score.cuh`, mode 5 `score_mma_rows` at `:280–348`):
- **Weight:** `w'_h = bf16(bf16(weights[r·32 + h]) / 64)` (`:299`).
- **Query:** the FP32 query, converted pairwise to BF16 by `fast_bf_pair` (`:295`) and laid out as the m16n8k16 B operand. Head `h` is column `n = h % 8` of head group `g = h / 8`.
- **Key:** 128 E4M3 bytes converted exactly to BF16 (`index_key_bits`, `:313–321`); one FP32 scale `s_k` per key at byte 128 (`:322`).
- **Dot:** `dot_h` comes from `mma.sync.m16n8k16.row.col.f32.bf16.bf16.f32` over k-steps 0..7 in order, each accumulating into the previous result, starting from zero (`:328–334`).
- **Chain:** sequential over the heads, no tree (`:335–341`):
  ```
  S = 0.0f
  for h = 0..31:  S = fmaf(fmaxf(0, dot_h * s_k), w'_h, S)
  score[r][k] = (ids && ids[r][k] < 0) ? -inf : S          (:342–345)
  ```

So the score is `Σ_h w'_h · relu(s_k · (q_h · k))`, with the key scale applied after the dot and before the ReLU. It is one left-to-right `fmaf` chain from `+0.0`, h = 0..31. Mode 2 (`score_mma_keys<false>`, `:236–247`) runs the same chain after a shared-memory transpose; mode 5 is bit-identical to it by r3.

**Mode 5's epilogue (the cost).** Lane L < 16 owns key L. For each h it issues two `__shfl_sync` from lane `4(L % 8) + (h % 8)/2`: element `h % 2` for keys 0–7 and `2 + h % 2` for keys 8–15 (`:338–339`). A select keeps one of the two (`:340`). Then one `fmaf`. That is 64 SHFL + 32 SEL per row per 16-key tile, half of them discarded, while lanes 16–31 compute a chain whose result is never used.

**Rank keys.** The scorer writes only FP32 scores. The 64-bit rank keys (score bits ‖ inverted position) are built by the selection kernels (`WW_INDEX_SELECT_BATCH` / `_RADIX`) from those scores, so they are identical when the scores are.

## 2. The new epilogue

**Starting point: where the dots already are.** After the 32 MMAs, the C fragment of lane L holds the dots of two keys: `pair = L/4` (elements 0, 1) and `pair + 8` (elements 2, 3). Across groups g = 0..3 it holds 8 heads of each key. A key's 32 heads therefore sit in the 4 lanes of one quad. Instead of moving 32 dots to one lane, the relay moves the 1-float partial sum S along the quad, in head order.

**Mode 6, permuted (`QuadRelay<true>`, `native/attention_score.cuh:376–492`).**
1. The B tile is filled with head `h` at group `(h % 8)/2`, column `2(h/8) + h % 2` (`:396–404`). The values and the k layout are mode 5's; only the column inside the 8-column tile moves.
2. Lane L then holds heads `8(L%4) .. 8(L%4)+7`, its k-th head (ascending) in `c[k/2][k%2]` (keys `pair`) and `c[k/2][2+k%2]` (keys `pair+8`).
3. Each lane precomputes `x_k = fmaxf(0, c * s)` for its 8 heads × 2 keys (`:457–458`). This is the same `fmul` then `fmaxf` as mode 5. The `fmaxf` stops any contraction into the `fmaf`.
4. **Four stages.** Stage t runs on the lanes with `quad == t` and chains its 8 heads into S (`:463–478`). Before stages 1–3, S comes from lane `quad − 1` by `__shfl_sync` (2 per stage: keys `pair` and `pair+8`).
5. Lane `4·pair + 3` commits the two scores, with mode 5's `ids`/−inf rule (`:480–489`).

**Mode 7, in place (`QuadRelay<false>`).** Mode 5's B columns. Lane L holds heads `8g + 2(L%4) + e`, its k-th again in `c[k/2][k%2]`. That gives 16 stages of 2 heads (`stage t` on quad `t % 4`, heads `2t, 2t+1`) and 15 hand-offs.

**Both modes.** The B tile is stored as `uint4[group][k-pair][lane]`, so one 16-byte LDS feeds two MMAs. The MMA order per accumulator is still k = 0..7, because each MMA consumes the previous one's C. Shared memory per row stays 8,320 B, launch shape and `multirow_shape` grid are unchanged. `multirow_shape` is now a template over the launched kernel, so each overload gets its own `cudaFuncSetAttribute(MaxDynamicSharedMemorySize)` and occupancy table (`:506–542`). Dispatch: `launch_index_scores`, modes 6 and 7 (`:546–563`).

## 3. Exactness proof sketch

Per (row r, key k, head h), mode 6/7 against mode 5:
1. **A operand.** The same key bytes, the same `index_key_bits`, the same register slots (the tile/lane code is copied verbatim).
2. **B operand.** The same `fast_bf_pair(q)` bits.
   - Mode 7: same register and column.
   - Mode 6: same register (k index) but a different column n inside the tile.
3. **Dot.** The same MMA instruction, the same 8-step chain from zero.
   - The dot for (row m, column n) depends only on A row m, B column n and the input C element. That is mode 5's own assumption ("MMA elements are independent per (key, head)").
   - **Mode 6 also needs the result to be independent of n's position.** Tensor cores compute every output element on identical datapaths, and nothing in the PTX semantics makes an element's rounding depend on its column. Still, it is a hardware assumption, not proven from the ISA text. **Mode 7 needs no extra assumption**: same row, same column as mode 5.
4. **Per-head term.** The same `dot * s_k` (FP32 RN multiply), the same `fmaxf(0, ·)` and the same `w'_h` value from shared memory.
5. **Chain.** Mode 5 computes `S_{h+1} = fmaf(x_h, w'_h, S_h)` from `S_0 = +0.0f`. The relay computes exactly these 32 `fmaf`s in the order h = 0..31 (mode 6: stage t = heads 8t..8t+7; mode 7: stage t = heads 2t, 2t+1). Only the lane that executes them changes, and `__shfl_sync` moves S bit for bit. The multiply operands' order in `fmaf` is commutative and exact.
6. **Commit.** The same `slot < width` set (mode 5: `key >= 0` ⇔ `lane < 16 && slot < width`), the same `ids` read and −inf rule, the same address. Masked lanes (past `width`) read key 0 or their slot's key as before and are never committed. Their scale is 0, as in mode 5.

Hence `score_6 == score_7 == score_5` bit for bit, provided only (3) for mode 6. The GPU test checks both modes on every score.

## 4. SASS (`cuobjdump -sass` of the build's `attention.o`, sm_120f, `nvcc -O3`, the build's flags)

Counts are for the row loop: one row × one 16-key tile per warp, from its back-edge.

| Kernel | REG | Stack/local | HMMA | SHFL | LDS | SEL/FSEL | FFMA | FMUL | FMNMX | LDG/STG | Instrs in row loop |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mode 5 `score_mma_rows` (main) | 96 | 0 / 0 | 32 | **64** | 72 | 32 + 1 | 32 | 32 | 32 | 1 / 1 | **325** |
| mode 6 `score_mma_rows<true>` | 100 | 0 / 0 | 32 | **6** | **18** | 0 + 2 | 64 | 16 | 16 | 2 / 2 | **221** |
| mode 7 `score_mma_rows<false>` | 93 | 0 / 0 | 32 | 30 | 20 | 0 + 4 | 64 | 16 | 16 | 2 / 2 | 241 |

- **Per row and tile:**
  - MIO ops (LDS + SHFL) 136 → 24 (mode 6) / 50 (mode 7);
  - issued instructions −32 % / −26 %;
  - tensor-pipe instructions unchanged (32 HMMA.16816.F32.BF16).
- **FFMA doubles (32 → 64):** each stage issues its `fmaf`s for the whole warp while one lane in four keeps the result. The relu/scale work halves (32 → 16 FMUL/FMNMX), because all 32 lanes now hold useful dots.
- **No spills.** `STACK 0`, `LOCAL 0`. Registers stay under the `__launch_bounds__(512, 1)` cap of 128. Residency is unchanged: one 512-thread CTA per SM at 96 or 100 registers.
- **Everything else is byte-identical.** All 90 kernels of `attention.o` that exist on `main`, mode 5 included, are byte-identical in SASS (scripted per-function diff). The two new kernels are the only additions.
- The tool scripts were scratch files in `/tmp/ds4-scorer-epi-sass` (`rowloop.py`), not committed.

**Expected time (estimate, not measured).**
- r3 measured mode 5 at ~8.6 µs per row + ~11 µs per call (202k × 7 rows 70.1 µs, 404k × 5 91.6 µs).
- If the per-row part is MIO/issue-bound, as the roofline says ("64 shuffles + 96 FP32 ops per 16-key tile per row against 32 MMAs"), mode 6 should bring it to ~5–6.5 µs per row:
  - 202k × 7: ~50–57 µs;
  - 404k × 5: ~70–80 µs.
- Applied to the r75 C6 family (indexer score 2.29 ms on the path, of which ~1.8 ms is mode 5 rows), that gives **−0.4 to −0.8 ms C6** and ~−0.1 ms C1.
- If the kernel is instead tensor- or latency-bound, the gain is smaller (doubt 2).

## 5. Tests

| Test | Where | Result |
|---|---|---|
| `score_epilogue_flag_selects_the_relay_only_for_mode5` (new, CPU) | `src/attention.rs` | **ok**. Strict parse (`2` → 6, `3` → 7, anything else → 5). The relay replaces mode 5 only where level 3 picks it. Modes 0–4 unchanged. CP maps 6/7 to 2. The index batch accepts 6/7 tiles |
| `multirow_index_mode_needs_a_shared_dense_scan` (CPU) | | ok, unchanged |
| Full CPU suite `cargo test --release --locked --features recipe-prefill,flashinfer-prefill` | | **303 + 10 passed, 0 failed** (88 + 1 ignored) |
| `env -u SHELLOPTS bash tests/run_moe_pressure.sh <libds4.a>` | | **pass** (rc 0) |
| `cuda_index_score_epilogue_matches_mode3` (new, **ignored, GPU**) | `src/attention.rs` | pending. Random E4M3 keys (every 61st all zero), scales 2^-12..2^3 (half not powers of two), signed queries, signed weights with ~1/13 zeros. Widths: 25k (ratio 1 and 2), 202k, 404k. Rows 1..9, causal ids (masked tails) and none. Every score of mode 6 **and** mode 7 bit-compared with mode 5; NaN fills catch unwritten slots; the masked-tail count is checked, and ≥ 1/8 of scores must be positive. Runs on each device in `WW_TEST_DEVICES` (e.g. `0,1`) |
| `cuda_index_matches_cpu_ranking_across_causal_thresholds` (GPU, extended) | | pending; now also runs modes 6 and 7 through `ds4_attn_index_select` (picks against the CPU ranking) |
| `cuda_index_select_batch_matches`, `cuda_index_select_radix_matches` (GPU, extended) | `src/attention_index_batch.rs` | pending; the batched selection now runs score modes 2, 5, 6, 7 |

## 6. A/B plan (GPU owner; r75 protocol, 2-sample cap)

1. **Identity first** (no server, both inference GPUs):
   ```bash
   cd /tmp/ds4-scorer-epi
   export CARGO_TARGET_DIR=/tmp/ds4-scorer-epi-target CUDA_HOME=/usr/local/cuda \
     WW_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2
   B="cargo test --release --locked --features recipe-prefill,flashinfer-prefill"
   WW_TEST_DEVICES=0,1 $B cuda_index_score_epilogue_matches_mode3 -- --ignored --nocapture
   WW_TEST_DEVICE=0 $B cuda_index_matches_cpu_ranking_across_causal_thresholds -- --ignored --nocapture
   WW_TEST_DEVICE=0 $B cuda_index_select_ -- --ignored --nocapture
   ```
   - **If mode 6 mismatches and mode 7 matches:** the column-position assumption is false. Use `=3` for the A/B and report it.
   - **If both mismatch:** stop. The proof has a hole.
2. **Image:** `cargo build --release --locked --features recipe-prefill,flashinfer-prefill && docker build -t ds4-flash-rs:tp2-scorer-epi-20261207 .`. With the flag unset it runs production (mode 5, byte-identical SASS).
3. **Bracket C / X / C2**, one boot each, in this order, with r75's drivers copied into a new results directory `$O` (`session.sh`, `arm.sh`, `check.py`, `analyze_gate.sh`, `cmp_gate.sh`; set `O` and the `/tmp/r75` paths inside them):
   ```bash
   C="WT=/tmp/ds4-scorer-epi,WW_IMAGE=ds4-flash-rs:tp2-scorer-epi-20261207,WW_STEP_TIMING=1"
   K="CHECK=--off,CHECK=--arena2"
   env -u SHELLOPTS bash $O/session.sh "EC1:abx,$C,$K" "EX:abx,$C,WW_INDEX_SCORE_EPILOGUE=2,$K" "EC2:abx,$C,$K"
   ```
   - `abx` = prime (cold six-client 404k), C6 404k × 2 waves, C1 404k × 2 waves, 25k C6 × 2 waves.
   - Two samples per measured phase, no more. Quote the ±8 % band for C6 tok/s.
4. **nsys light gate**, one boot each:
   ```bash
   env -u SHELLOPTS bash $O/session.sh "GEC:gate,$C,$K" "GEX:gate,$C,WW_INDEX_SCORE_EPILOGUE=2,$K"
   env -u SHELLOPTS bash $O/analyze_gate.sh GEC GEX && env -u SHELLOPTS bash $O/cmp_gate.sh GEC GEX
   ```
   `analyze_gate.sh` runs `nsys_idle_ledger.py --layers --pairs --json` → `nsys_path_families.py`. Add `score_mma_rows` to its `K` list for `nsys_phase_shapes.py`. The kernel short name is still `score_mma_rows`, so the family `indexer score (score_mma_*)` compares across arms with no tooling change.

**Gates:**
- **sha256 identity:** `rows[*].sha256` identical in EC1, EX and EC2 for prime, C6, C1 and 25k (`check.py`; all tools send `temperature: 0`).
- **nsys (C6 traced):**
  - indexer score family on the path **−0.5 ms or more** against GEC (r75: 2.29 ms);
  - `score_mma_rows` 202k × 7 ≤ 60 µs and 404k × 5 ≤ 80 µs per launch (r3: 70.1 / 91.6);
  - nothing else on the path worse by > 0.2 ms.
- **Speed:** C6 `forward_ms` ≤ min(EC1, EC2) − 0.3; C1 flat or better.
- **Health:** no Xid, core or fatal line; watchdog silent; fills ≤ 1.05×; 25k within the EC1–EC2 band.
- **Promotion:** keep-gains rule. Promotion is the GPU owner's call (production.env + compose), not this branch.

## 7. REVIEW-CHECKLIST (self-audit)

- [x] **Default path unchanged.** Flag unset → `with_score_epilogue` returns mode 5 → the original `score_mma_rows` launch, whose SASS is byte-identical to `main` (as are the other 89 kernels of `attention.o`).
- [x] **Only the scorer touched.** `native/attention_score.cuh` (new overloads + dispatch); `src/attention.rs` (flag, mode mapping, tests); `src/attention_index_batch.rs` (one GPU test's mode list). No edit to `attention_fast_v2.cuh`, the `fast_group` dispatch in `attention.cu`, or `dense.cu`.
- [x] **Same per-head terms and order.** Same MMA chain, `fmul`, `fmaxf`, weight, and `fmaf` chain h = 0..31 from +0 (§3). No reassociation, no tree.
- [x] **Mode 6's column-position assumption** is named (§3, doubt 1) and covered by mode 7 plus the GPU test.
- [x] **Commit set** is identical (`slot < width`), with the same `ids`/−inf rule.
- [x] **Same shared memory and launch shape.** `cudaFuncSetAttribute` is applied per launched overload (`multirow_shape<Kernel>`), with no new buffers, host syncs or allocations, so the kernel is graph-capture safe like mode 5.
- [x] **Fallback rules unchanged:** rows < 2 or non-dense keys → mode 2. CP → mode 2. The index batch's FP8 exclusion (modes 3/4) does not catch 6/7, and the native `ib_plan` takes them.
- [x] **No spills:** `cuobjdump -res-usage` shows STACK 0 and LOCAL 0 for both new kernels.
- [x] **Flag:** read once (`OnceLock`), strict parse. Bare key in `gen_override.py` EXTRA; `override.yml` regenerated by the script (one added line). `docs/engine.md` row added.
- [x] **Kernel short name unchanged** (`score_mma_rows`), so the nsys families match.
- [x] **No secrets:** `git diff --cached | grep -n 'sk-'` finds nothing.
- [ ] GPU identity tests, A/B and nsys gate: pending (GPU owner).

## 8. Doubts

1. **Mode 6's column-position invariance** (§3 item 3) is a hardware assumption. If the GPU test fails for mode 6 only, mode 7 keeps most of the MIO saving (50 MIO ops against 136) with no new assumption.
2. **Is the epilogue really the limiter?** The roofline's attribution ("MMA + epilogue") comes from one-pass ncu metrics (no stall breakdown). If the per-row time is bound by HMMA issue and latency, the 32-HMMA chain per row dominates and the gain is closer to the issue-slot saving (−32 %) or less.
3. **More FFMA issues.** Each stage issues `fmaf` for the whole warp (64 per row-tile instead of 32). The FP32 pipe has 4× the SHFL throughput, so this should be cheap. But the relay's critical path per row is serial: mode 6 is 4 × 8 dependent FFMA (lo/hi interleaved) + 3 SHFL latencies; mode 7 is 16 × 2 FFMA + 15 SHFL latencies. 16 warps per SM have to hide it. Mode 7 is the likelier one to be latency-bound.
4. **Stores.** Each row now does two 32-byte STG and two `ids` loads per tile (lanes `4·pair + 3`) instead of one 64-byte STG and one load. The bytes and sectors are the same.
5. **Not done:** a skewed pipeline over rows, which would let every lane do useful FFMA in every stage. It needs runtime-indexed C registers (selects or local memory), so it was not attempted.
