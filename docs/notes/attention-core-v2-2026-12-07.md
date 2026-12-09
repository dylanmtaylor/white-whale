<!-- status: promoted
conclusion: Attention core stage A, `WW_FAST_ATTN_V2`; live.
link: ../../benchmarks/reports/r75-kernel-levers-20261207.md
-->
# Attention core stage A: `WW_FAST_ATTN_V2` (2026-12-07)

CPU-only engineering. No GPU, container or harness was touched. Branch `experiment/attention-core-a` from `main` (`6f26940`, production r73) with `docs/kernel-roofline-r73` merged. This is item #3 of the ranked plan in [kernel-roofline-r73](kernel-roofline-r73-2026-12-07.md) §4.3 (rank 1 by headroom, §2).

**Status.**
- Built, default off: `WW_FAST_ATTN_V2=1` enables it, and nothing else does.
- New kernels in `native/attention_fast_v2.cuh`. The v1 kernels are unchanged: their SASS is byte-identical before and after this branch.
- The bit-exactness argument is per kernel (§3). A CPU model of every MMA operand confirms the index math (`tools/check_attention_v2_fragments.py`).
- The ignored GPU identity test `cuda_fast_attn_v2_matches_v1` is written but **not run** (no GPU here). It is the first thing the GPU owner runs.
- Full CPU suite and `tests/run_moe_pressure.sh` pass.

## 0. Summary

| Kernel | Today (v1) | Stage A (v2) | Global loads per key, v1 → v2 | Exact by |
|---|---|---|---|---|
| `fast_keys_g` → `fast_keys_g2` | one 256-thread CTA per (key, row), 1–2 B per thread, 23,680 CTAs at 37 rows | one warp per key, 4 keys per warp, 32 keys per CTA, 8/16-byte vectors, all picks loaded first | compressed 30 (+8 picks) → 7 (+1); window 16 → 2; stores 16 × 2 B → 2 × 16 B | the same per-element conversion expression |
| `fast_qk_g` → `fast_qk_g2` | per MMA: 8 scalar FP32 q loads + 8 BF16 conversions + 2 × 4-byte key loads | q → BF16 once per CTA into shared memory; K in a 2-stage per-warp `cp.async` ring; `ldmatrix.x4` for A and B | 40 → 3 per key (per 16-head group); conversions 32 → 4 warp instructions per key | the same BF16 RN of the same q, the same key bits, the same `mma.sync` sequence |
| `fast_softmax_g` | (unchanged) | reused as is | — | same kernel |
| `fast_pv_g` → `fast_pv_g2` | per MMA: 4 strided 2-byte V loads + 4 P loads, the same P loaded by all 8 warps | V (32 keys × 64 features) and P (16 heads × 32 keys) in a 2-stage `cp.async` ring; `ldmatrix.x4.trans` for V, `ldmatrix.x4` for P | 4 → 0.31 per key (+0.75 `ldmatrix`) | the same BF16 operands, the same MMA and `fmaf` order, c reset per 64-key tile |

**Expected:**
- per-layer core at 37 rows: ~140 µs → ~60–75 µs; at 10 rows: ~47 → ~22–28 µs (§6).
- That puts the on-path family at C6 **5.67 → ~2.4–3.0 ms** and at C1 **1.68 → ~0.75–0.95 ms**. Untraced (× 0.85): C6 −2.2 to −2.8 ms, C1 −0.6 to −0.8 ms.

**The requested nsys gate (≤ 1.6 / ≤ 0.45 ms) is probably out of reach for stage A alone.** See §6 and §10.
- The roofline doc's own §4.3 gate for stage A is ≤ 3.0 / ≤ 0.9.
- Reaching 1.6 / 0.45 needs the next exact step as well: one CTA per key tile covering all head groups (keys and V read from L2 once instead of four times), or the stage B fusion.

## 1. Where the core sits

- **Callers.** Production decode (`WW_GROUP_ATTN=1`, `WW_FAST_ATTN=1` in `production.env`) runs the core once per owner layer through:
  - `ds4_attn_sparse_fast_group` (`native/attention.cu:601`, called from `src/attention.rs:2771`, and `:3142` in decode-graph mode);
  - the TP head-split twin `ds4_attn_sparse_fast_group_heads` (`:607`; `WW_DECODE_TP`, not production).
- **Both now go through `fast_group_launch`** (`native/attention.cu:560`). It launches v1 exactly as before, or v2 when `WW_FAST_ATTN_V2=1` (read once, `:541`).
- **Shapes** (`config.json` / `attention.cu:24`):
  - dim 512 = 448 FP8 "nope" + 64 BF16 rope; 64 heads; window 128; top-k 512.
  - `cols` = 128 + 512 = 640 (10 tiles of 64).
  - A compressed KV row is 584 B: 448 e4m3 codes, 64 BF16 rope, 7 exponent bytes and a pad (`unpack_value`, `attention.cu:257`).
  - Rows per launch: C1 ≈ 8–10 (verification rows), C6 ≈ 33–40 (`owner-phase-kernels` histogram, 88 % ≥ 32).
- **Scratch** (`FastWorkspace`, `attention.cu:498`), per launch: packed BF16 keys `total × cols × 512`, FP32 scores `total × 64 × cols`, BF16 probs, per-tile scales `total × 64 × 10`, divisors `total × 64`. v2 uses **the same slices**: no new layout, no extra bytes, no arena-v2 audit item.

## 2. Today's data flow per kernel, and its inefficiencies

The static counts below come from `cuobjdump -sass` on sm_120f (`benchmarks/harness/analysis/sass_count.py`).

### 2.1 `fast_keys_g` (`native/attention_fast.cuh:251`)

**Grid and inputs.**
- Grid `(cols, total)` × 256 threads: one CTA per (key column, token row), i.e. 6,400 CTAs at 10 rows and 23,680 at 37.
- Every CTA first re-loads its 80-byte `FastTok` (`:253`) and `fast_valid`'s pick (`:257`).

**Per element `e = tid + 256 j`** (2 per thread):
- **Window row:** a 2-byte copy `out[e] = v[e]` (`:260`).
- **Compressed row:** `__float2bfloat16_rn(unpack_value(v, e))` (`:264`). `unpack_value` loads the code byte **and** the exponent byte `row[576 + e/64]` (`attention.cu:257`), so 2 one-byte loads per element.
- **Invalid key:** a 2-byte zero.

**SASS:** `LD.E.U8` ×10, `LD.E.U16` ×10 and `STG.E.U16` ×15 (static). The loads are generic `LD`, because the pointers come from the descriptor.

**Inefficiencies:**
- **Per gathered key:** ~30 load instructions of 1–2 B per lane, plus 8 redundant pick loads (one per warp) and 16 two-byte store instructions.
- **Latency per CTA:** each CTA does ~1 µs of latency for 1 KB of output. 23,680 CTAs × 256 threads is ~21 waves at C6.

### 2.2 `fast_qk_g` (`native/attention_fast.cuh:270`)

**Grid and mapping.**
- Grid `(tiles, nheads/16, total)` × 256: CTA = (64-key tile, 16-head group, row). Warp w owns keys `p .. p+7`.
- A = q (16 heads × 16 k), B = K (16 k × 8 keys).

**The loop** over d = 0, 16, …, 496 (`:277`), per `mma.sync.m16n8k16` (`:279`):
- `fast_bf_pair(a[0],a[1])` … `fast_bf_pair(b[8],b[9])` (`:110`): **8 scalar FP32 loads of q** (`LD.E`, generic) **and 8 F2F.BF16.F32 conversions**;
- 2 × 4-byte key loads (`LDG.E`).

**SASS** (unroll-4 body): `LD.E` ×32, `F2F.BF16.F32` ×32, `LDG.E` ×8, `HMMA` ×4.

**Inefficiencies:**
- **q is reloaded and reconverted by every warp of every CTA, for every MMA:** 8 warps × 10 tiles × 4 groups per row. It hits L1, but it is ~10 LSU instructions + 8 conversions per MMA, so the tensor pipe idles (5.5 % of BF16 peak, roofline row #4).
- **Key loads** are 4 B per lane with 8 rows × 16 B per instruction (50 % sector use).

### 2.3 `fast_softmax_g` (`native/attention_fast.cuh:289`)

- Grid `(nheads, total)` × 256: one CTA per (head, row).
  - Loads scores (coalesced FP32) and picks into shared memory.
  - Per-64-column maxima: 10 threads × 64 serial `fmaxf`.
  - Prefix max on thread 0.
  - Scales, BF16 probs, then the thread-strided sum + warp tree + ordered partial sum for the divisor.
- **Not changed.** Its reductions are order-sensitive (`fmaxf` sign of zero, FP32 sums), it is ~2–3 µs at C1 (r4-6 "on its floor") and ~7 µs at C6, and the roofline plan assigns it to stage B (fusion with the same order).

### 2.4 `fast_pv_g` (`native/attention_fast.cuh:329`)

**Grid and mapping.**
- Grid `(dim/64, nheads/16, total)` × 256: CTA = (64 features, 16 heads, row). Warp w owns features `f .. f+7`.
- A = P (16 heads × 16 keys), B = V (16 keys × 8 features).

**Per MMA** (`:341`), j = 0, 16, 32, 48 inside each 64-key tile g:
- `fast_v_pair(k)`, `fast_v_pair(k+8*dim)` (`:186`): **4 two-byte V loads 1 KB apart** (`LDG.E.U16`, a different key row each);
- 4 × 4-byte P loads.

After the 4 MMAs, `fmaf(c, scale_g, acc)` (`:349`).

**SASS:** `LDG.E.U16` ×16, `LDG.E` ×22, `HMMA` ×4.

**Inefficiencies:**
- **V is read as strided 16-bit scalars.** Each instruction touches 8 rows × 2 B per 32-byte sector, i.e. a sector per element pair.
- **The same P fragments are loaded by all 8 warps** of the CTA (only the features differ).
- The tile's `scales` load sits behind the MMAs.

### 2.5 Shared inefficiency

The packed keys (1 KB per key, written by `fast_keys_g`) are read back from L2 by 4 head-group CTAs in `fast_qk_g` and 4 more in `fast_pv_g`. At 37 rows that is 23.7 MB written, then ~95 MB read by each of qk and pv. Stage A does not change this L2 re-read factor (§6, §10).

## 3. What changed per kernel, and why the result is bit-identical

The criterion: every output element (packed key, score, BF16 prob, scale, divisor, output) must see the same value-touching operations, in the same order, on the same operand bits. Data movement (which instruction loads a value, where it is staged, the order of independent loads) does not touch values.

### 3.1 `fast_keys_g2` (`native/attention_fast_v2.cuh:88`)

**Mapping.**
- Grid `(cols/32, total)` × 256, `__launch_bounds__(256, 4)`.
- Warp w of CTA x owns keys `p0 .. p0+3`, with `p0 = 32x + 4w`.
- Lane l owns elements `16l .. 16l+15` of each key.

**Phase 0: the picks.** All four keys' picks are loaded first (`__ldg`; one round trip instead of four). `valid` is `fast_valid`'s predicate written out (window: `p >= first && p < first + nwindow`; compressed: `p < span + width && pick >= 0`).

**Phase 1: loads** (no conversions):

| Source | Lanes | Loads (`__ldg`, read-only) |
|---|---|---|
| Window row | all | 2 × 16 B at `v + 32l` |
| Compressed row | 0–27 | 2 × 8 B of codes at `v + 16l` + the exponent byte `v[576 + l/4]` (= `576 + e/64` for every e of the lane, since 16 | 64) |
| Compressed row | 28–31 | 4 × 8 B of rope at `v + 448 + 32(l−28)` (= `448 + 2(e−448)`) |

Rows are 8-byte aligned (584 = 8 × 73 from a 256-byte-aligned base), so no compressed row is 16-byte aligned for odd ids, hence 8-byte vectors.

**Phase 2: convert and store** (2 × 16 B per lane):
- code bytes: `__float2bfloat16_rn(fp8_value(code) * __uint_as_float(exp << 23))` (`nope_bits`). This is `unpack_value`'s expression followed by v1's conversion: one FP32 multiply (no contraction possible) and one RN conversion;
- rope: `__float2bfloat16_rn(__bfloat162float(x))` (`rope_bits`). This is kept on purpose instead of a raw copy, so any NaN payload is canonicalised exactly as v1 does;
- window: the bits copied;
- invalid key: zeros (`__float2bfloat16_rn(0.f)`).

**Fallbacks.** A window source not 16-byte aligned, or a cache base not 8-byte aligned, takes v1's scalar loop verbatim (kinds 3/4). The engine never produces either; the test forces both.

**Exactness.** Same expression per element, same inputs.
- **Caveat:** ptxas emits `F2F.BF16.F32` for most v2 conversions where v1 got `F2FP.BF16.F32.PACK_AB`. Both are `cvt.rn.bf16.f32` semantics (RN-even). Finite and ±inf inputs round identically.
- The only conceivable difference is a NaN payload. The GPU test enumerates **every** (e4m3 code, exponent byte) pair, including NaN codes, exponent 0 (×0) and 255 (×inf → NaN), and **every** BF16 rope bit pattern, and compares the packed keys bit for bit.

### 3.2 `fast_qk_g2` (`native/attention_fast_v2.cuh:187`)

**Grid** `(tiles, nheads/16, total)` × 256, as v1.

**Shared memory:**
- `qs`: 16 heads × 512 BF16 = 16,384 B. Row h's 16-byte chunk c is stored at `c ^ (h & 7)`: an XOR swizzle, so `ldmatrix` phases are conflict-free without padding.
- `ks[warp][2]`: per warp, two stages of 8 keys × 64 dims = 1,024 B each. Key r's chunk c is stored at `c ^ r`. 16,384 B in total.

**Data flow:**
- K chunks 0 and 1 are issued with `cp.async.cg` 16 B (2 per lane per chunk, coalesced 128-byte rows) before the q conversion, so they overlap it.
- q: `float4` loads (`__ldg`), each element `__float2bfloat16_rn` via v1's own `fast_bf_pair`, then 8-byte shared stores. A scalar fallback covers an unaligned q. One `__syncthreads`.
- Loop over 8 chunks of 64 dims:
  - `cp.async.wait_group` + `__syncwarp`;
  - per 32 dims: one `ldmatrix.x4` gives B for dims e and e+16 (b0, b1, b0′, b1′);
  - per 16 dims: one `ldmatrix.x4` gives A (a0 = heads 0–7 at k e, a1 = heads 8–15 at e, a2 = heads 0–7 at e+8, a3 = heads 8–15 at e+8);
  - then `fast_mma(a0,a1,a2,a3,b0,b1,c)`;
  - finally `__syncwarp` and the refill of the freed stage with chunk + 2.

**Exactness.**
- **A registers:** lane `4g+q` holds (head g / g+8, k e+2q..e+2q+1 / e+8+2q..). These are exactly `fast_bf_pair(a[0],a[1]), fast_bf_pair(b[0],b[1]), fast_bf_pair(a[8],a[9]), fast_bf_pair(b[8],b[9])` of v1 (`:279`): the same FP32 q elements, the same RN conversion. Both versions compile it to the same `F2F.BF16.F32`.
- **B registers:** the same key bits at the same (key `p + g`, k e+2q.. / e+8+2q..) as v1's two 4-byte loads.
- **The MMA sequence** is e = 0, 16, …, 496 into one accumulator initialised to 0, as v1 (v1's `#pragma unroll 4` keeps the order; the chain is serial).
- **The epilogue** is the same `c * rsqrtf(float(dim))` stores.
- **The output element (head, key)** depends only on A row head and B column key: the MMA's per-element dot product does not depend on the other rows or columns. The tile assignment (head lane = head mod 16, key column = key mod 8) is v1's.
- **Checked on the CPU:** `tools/check_attention_v2_fragments.py` models shared memory as labelled elements, `cp.async`/conversion stores and `ldmatrix` per the PTX ISA. For 3 warps × 32 MMAs × 32 lanes, every operand register carries the same (tensor, row, k) labels in the same order as v1, and every `ldmatrix` phase is bank-conflict-free. Negative controls (a dropped swizzle, a dropped `.trans`, a swapped matrix index) fail.

### 3.3 `fast_softmax_g`

Unchanged and shared by both versions.

### 3.4 `fast_pv_g2` (`native/attention_fast_v2.cuh:262`)

**Grid** `(dim/64, nheads/16, total)` × 256, as v1.

**Shared memory**, two stages of:
- V: 32 keys × 64 features, 4,096 B. Key r's chunk c is stored at `c ^ (r & 7)`.
- P: 16 heads × 32 keys, rows padded to 80 B: 1,280 B.

Total 10,752 B.

**Data flow.**
- Sub-tile s = 32 keys (two per v1 64-key tile).
- Every thread issues one 16-byte `cp.async` of V; threads 0–63 issue one of P.
- Loop:
  - if s is odd, prefetch the tile's two scales (moved before the wait so their latency overlaps it; same values);
  - `wait_group` + `__syncthreads`;
  - if s is even, `c = 0`;
  - one `ldmatrix.x4.trans` on V gives b0, b1 (keys 0–15) and b0′, b1′ (keys 16–31) for the warp's 8 features;
  - two `ldmatrix.x4` on P give A for keys 0 and 16;
  - two `fast_mma`;
  - if s is odd, v1's `fmaf(c, scale, acc)` ×4;
  - `__syncthreads`, then refill the stage with s + 2.
- **Epilogue:** v1's `bf16(acc / divisor)`.

**Exactness.**
- **B:** `.trans` delivers to lane `4g+q` (V[key 2q][f+g], V[key 2q+1][f+g]) and the same at keys +8. That is exactly `fast_v_pair(k)`, `fast_v_pair(k+8*dim)` (`:186`).
- **A:** P (head g / g+8, keys 2q.. / 2q+8..) is v1's four 4-byte P loads.
- **Order:** per 64-key tile g, c is reset, the MMAs run at keys 0, 16 (sub-tile 2g) then 32, 48 (sub-tile 2g+1), then the same 4 `fmaf` with `scales[row*tiles+g]`. v1's order is j = 0, 16, 32, 48 then the `fmaf`.
- **Divisor and output stores:** identical expressions.
- The CPU model checks all 40 MMAs × 32 lanes for 3 warps.

### 3.5 What else could differ

| Item | Status |
|---|---|
| Read-only loads | `__ldg` / `cp.async.cg` / `.nc` loads read data written by earlier kernels in stream order. Nothing is written in the same kernel |
| Uninitialised data | None read: every K/V/P element staged was written by `fast_keys_g2` / `fast_softmax_g` for these rows. P rows `head0 .. head0+15` are < `nheads`, within the 64-head slice |
| Out-of-range reads | None: K rows `p .. p+7` < cols, V rows `k0 .. k0+31` < cols, probs columns < cols |
| Aliasing | `packed` and the cache/window sources are distinct buffers (`__restrict__` is honest) |
| Floating-point mode | Same TU, same flags (`-O3`, no fast-math); no new contractions possible (no adds next to the multiplies) |

## 4. Shared memory and occupancy

**sm_120 limits:** 100 KB shared memory per SM, 1 KB reserved per CTA, 64K registers, 1,536 threads (6 CTAs of 256) per SM, 188 SMs.

| Kernel | Registers | Shared memory per CTA | Limit | CTAs/SM (warps) | CTAs at C1 10 rows / C6 37 rows | Waves C1 / C6 |
|---|---:|---:|---|---|---|---|
| `fast_keys_g` | 36 | 0 | threads | 6 (48) | 6,400 / 23,680 | 5.7 / 21 |
| `fast_keys_g2` | 64 (cap 4/SM) | 0 | registers | 4 (32) | 200 / 740 | 0.27 / 0.98 |
| `fast_qk_g` | 44 | 0 | registers | 5 (40) | 400 / 1,480 | 0.43 / 1.6 |
| `fast_qk_g2` | 42 | 32,768 | shared memory | 3 (24) | 400 / 1,480 | 0.71 / 2.6 |
| `fast_softmax_g` | 40 | 2,640 | threads | 6 (48) | 640 / 2,368 | (unchanged) |
| `fast_pv_g` | 40 | 0 | threads | 6 (48) | 320 / 1,184 | 0.28 / 1.05 |
| `fast_pv_g2` | 38 | 10,752 | threads | 6 (48) | 320 / 1,184 | 0.28 / 1.05 |

- **0 spills everywhere, 0 stack.**
- **`fast_qk_g2` at C6 drops from 5 to 3 CTAs per SM.** Each CTA does ~10× fewer LSU instructions, and the in-flight `cp.async` per SM is 3 × 8 warps × 1 KB = 24 KB.
  - If ncu shows a wave tail, the alternative is 32-dim K chunks (8 KB K ring → 24.6 KB → 4 CTAs per SM). That is not built; the identity proof is unchanged, since only the chunk size of the ring changes.
- **Carveout.** The engine does not set one. The CUDA default lets the driver pick the shared-memory size per launch "to avoid shared memory occupancy bottlenecks" (sm_8x+ behaviour). ncu's `launch__occupancy_limit_shared_mem` / `sm__warps_active` will confirm the 3 / 6 CTAs. If the driver picks a smaller carveout next to concurrent kernels (hop pollers), set `cudaFuncAttributePreferredSharedMemoryCarveout` for the two kernels. It is deliberately not set here, because a forced carveout can stop co-residency with the pollers.

## 5. SASS, before and after

**Tooling.** sm_120f, `nvcc -O3 -arch=sm_120f`, the TU as built by `build.rs`. Static instruction counts per kernel, from `sass_count.py <dump> fast_keys_g,fast_qk_g,fast_pv_g,fast_keys_g2,fast_qk_g2,fast_pv_g2`.

**v1 is untouched:** the SASS of `fast_keys_g`, `fast_qk_g`, `fast_softmax_g` and `fast_pv_g` is identical before and after.

| | v1 | v2 |
|---|---|---|
| **keys:** loads (vector path) | `LD.E.U8` ×10, `LD.E.U16` ×10 (1–2 B) | `LDG.E.64.CONSTANT` ×30 static (6 per key: lanes < 28 take 2, lanes ≥ 28 take 4, as predicated instructions), `LDG.E.128.CONSTANT` ×8 (window, 2 per key), `LDG.E.U8.CONSTANT` ×4 (exponent), `LDG.E.CONSTANT` picks ×4 issued back to back |
| keys: stores | `STG.E.U16` ×15 | `STG.E.128` ×24 (2 per key per path) |
| keys: per gathered key (warp instructions, dynamic) | compressed 30 loads + 8 picks + 16 stores; window 16 + 16 | compressed 7 + 1 + 2; window 2 + 2 |
| keys: scalar fallback | — | v1's loop, static only (`LD.E.U8` ×32, `LD.E.U16` ×28, `STG.E.U16` ×32), never taken in the engine |
| **qk:** loop body | 4 `HMMA` with `LD.E` ×32 (q), `F2F.BF16.F32` ×32, `LDG.E` ×8 (k) | 4 `HMMA` with `LDSM.16.M88.4` ×6, `LDGSTS.E.BYPASS.128` ×2 per lane per chunk, `DEPBAR` + warp sync; 0 conversions in the loop |
| qk: q prologue | — | `LDG.E.128.CONSTANT` + `F2F.BF16.F32` ×(16 × 512 / 256 = 32 per thread), `STS` |
| qk: per key per 16-head group | 40 global loads, 32 F2F | 3 global (2 `LDGSTS.128` + 1 q `LDG.128`), 6 `LDSM`, 4 F2F |
| **pv:** loop body | 4 `HMMA` with `LDG.E.U16` ×16 (V), `LDG.E` ×16 (P) + scales | 2 `HMMA` per 32-key sub-tile with `LDSM.16.MT88.4` ×1, `LDSM.16.M88.4` ×2, `LDGSTS.E.BYPASS.128` ≤ 2 per thread, 2 `BAR.SYNC`. The `@!PT LDS RZ,[RZ]` lines before each `LDGSTS` are ptxas never-executed padding |
| pv: per key | 4 global loads (2 B / 4 B) | 0.31 `LDGSTS.128` + 0.75 `LDSM` |
| **Registers / spills / shared memory** | keys 36 / 0 / 0; qk 44 / 0 / 0; pv 40 / 0 / 0 | keys 64 / 0 / 0; qk 42 / 0 / 32,768; pv 38 / 0 / 10,752 |

## 6. Expected effect (estimates, to be replaced by ncu)

At 37 rows, per owner layer:

| Kernel | Today (µs) | Bytes | Stage A (µs) | Reasoning |
|---|---:|---|---:|---|
| keys | 28.6 | ~11 MB DRAM, random 584 B rows; 23.7 MB of writes (L2-resident) | 12–16 | one round trip per warp for 4 keys, ~1 wave |
| qk | 61.6 | K 4 × 23.7 MB + q 10 × 4.8 MB from L2; 1.55 GFLOP | 22–28 | L2-bound at ~5–6 TB/s; MMA ~4 µs |
| softmax | 7.0 | — | 7.0 | unchanged |
| pv | 43.2 | V 4 × 23.7 MB + P 8 × 3 MB from L2 | 18–24 | L2-bound |
| **Sum** | **140** | | **~60–75** | |

- **At 10 rows:** 47 → ~22–28 µs. Launch and latency floors dominate; keys is one CTA per SM.
- **Family on the path** (40 owner layers per step, the roofline's 5.67 / 1.68):

  | | Today (ms) | Stage A (ms) | Untraced gain (× 0.85, ms) |
  |---|---:|---:|---:|
  | C6 | 5.67 | ~2.4–3.0 | −2.2 to −2.8 |
  | C1 | 1.68 | ~0.75–0.95 | −0.6 to −0.8 |

- The roofline doc's plan expected −2.7 / −0.75.
- **The remaining gap to ≤ 1.6 / ≤ 0.45 is the 4× L2 re-read of keys and V across head groups, plus the unchanged softmax** (0.28 ms C6 / 0.12 ms C1 by itself).

## 7. Tests

| Test | Kind | What it proves | Result here |
|---|---|---|---|
| `fast_attn_v2_flag_accepts_only_one` | CPU | Only `"1"` enables v2 (unset, empty, `0`, `2`, `11`, `true`, padded → off) | pass |
| `fast_attn_v2_plan_matches_v1_grids_and_fits_sm120` | CPU | For cols 64–1,024, rows 1–128, heads 16/32/64: v2 keys CTAs × 32 = cols; qk/softmax/pv grids = v1's; shared memory 32,768 / 10,752; 3 qk and 6 pv CTAs fit 100 KB; invalid shapes rejected | pass |
| `fast_group_scratch_layout_is_ordered` | CPU | The scratch slices (keys, scores, probs, scales, divisors) the GPU test diffs are ordered, aligned and sum to `ds4_attn_sparse_group_bytes` | pass |
| `tools/check_attention_v2_fragments.py` | CPU model | Every MMA operand register = v1's, in v1's order; `ldmatrix` conflict-free; keys byte/exponent mapping; negative controls fail | pass |
| `cuda_fast_attn_v2_matches_v1` | **GPU, ignored** | §7.1 | **not run** |
| Full CPU suite (`cargo test --release --locked --features recipe-prefill,flashinfer-prefill`) | CPU | No regression | **285 + 10 passed, 0 failed** (80 + 1 ignored) |
| `env -u SHELLOPTS bash tests/run_moe_pressure.sh <libds4.a>` | CPU (no visible GPU) | No regression | **exit 0** |

### 7.1 `cuda_fast_attn_v2_matches_v1`

**Inputs.**
- 202,076 ratio-2 compressed rows (404k-like), packed with the engine's `pack_values`, plus 1,024 raw rows that enumerate:
  - all 65,536 (e4m3 code, exponent byte) pairs (NaN codes, exponent 0 = ×0, exponent 255 = ×inf);
  - all 65,536 BF16 rope patterns (NaN payloads included).
- **Cases** (rows per session, width, position):
  - **1 row:** one session at 404,150.
  - **6, 36 and 48 rows:** six sessions with 1, 6 and 8 rows each. The six sessions are:
    - widths 512 / 512 / 448 / 384 / 512 / 320;
    - one session picks the exhaustive rows;
    - one has `current` misaligned by 2 B (window fallback);
    - one has q misaligned by 4 B (scalar q path);
    - one has the cache base misaligned by 1 B (compressed fallback);
    - one sits at position 70, so its window is left-padded.
  - **128 rows:** 64 + 64 rows, the second on the exhaustive rows. Every exhaustive row is gathered at least once.
- −1 picks are scattered throughout.
- Each case runs at **64 heads and 32 heads** (the TP launch).

**Comparison.**
- Both versions run through `ds4_attn_sparse_fast_group_version` (explicit version, independent of the env) on identically pre-filled scratch, with NaN-filled outputs carrying a 4,096-float canary tail.
- Bit-compared:
  - **the whole scratch**, reported per slice: gathered keys, FP32 scores, BF16 probs, per-tile scales `exp(m_tile − m_final)` and divisors. These are all the softmax / LSE state; this path exports no separate LSE. The final max is folded into the scales and the divisor;
  - every output float;
  - the canary.
- **Not vacuous:**
  - regular sessions must give finite outputs on the launched heads;
  - nothing may be written beyond `nheads`.

**Command:**

```bash
CUDA_HOME=/usr/local/cuda WW_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff \
WW_TEST_DEVICE=0 cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
  cuda_fast_attn_v2_matches_v1 -- --ignored --nocapture --test-threads=1
```

(`WW_TEST_DEVICE` is the container-local ordinal of an inference GPU.) Also re-run `cuda_grouped_sparse_fast_matches_per_session` and `cuda_tp_head_split_attention_matches_single_gpu` with `WW_FAST_ATTN_V2=1`. They then exercise v2 through the production entry points against the per-session (v1) kernels.

## 8. REVIEW-CHECKLIST (self-audit)

**Default path**
- [x] Flag unset, empty or not exactly `1`: `fast_attn_v2()` is a function-local static, false. `fast_group_launch` runs the v1 launches with the same grids, arguments and order as before (`native/attention.cu:580-587` vs the old bodies).
- [x] The v1 kernels are byte-identical in SASS before and after this branch.
- [x] `ds4_attn_sparse_fast_group_heads` keeps its `nheads` validation (`:609`). The non-TP entry passes `heads` as before.
- [x] No Rust-side behaviour change: only test externs and an `include!` of the test file.

**v2 path**
- [x] Same scratch slices and sizes (`FastWorkspace` unchanged). No allocation, no arena or pool interaction, nothing that needs a poison boot (none planned; optional).
- [x] Capture-safe: plain launches, no host sync, no attribute calls (decode-graph mode works unchanged).
- [x] `cols % 64 == 0` is guaranteed by `FastWorkspace`. v2 falls back to v1 otherwise (`:570`).
- [x] Every `cp.async` source is 16-byte aligned: K/V rows are 1 KB-strided from a 256-byte-aligned slice; P rows are `cols × 2` B with cols % 64 = 0. Every destination is 16-byte aligned (`__align__(128)`).
- [x] `cp.async` groups: two prologue groups. Each iteration waits for ≤ 1 pending group (0 on the last) and refills after a sync that ends all reads of that stage.
  - qk: `__syncwarp`, since the ring is per warp.
  - pv: `__syncthreads`, since the ring is shared.
- [x] `ldmatrix` and `cp.async` asm carry `"memory"` clobbers, so the compiler cannot move shared reads across the waits and syncs.
- [x] Register cap `__launch_bounds__(256, 4)` on keys: 64 registers, 0 spills (ptxas `-v`).
- [x] The TP launch (32 heads) is covered by the identity test and the plan test.
- [x] The flag is in `gen_override.py` EXTRA (bare key) and `override.yml` is regenerated (+1 line). `production.env`, `deploy/`, TODO.md, the ledger and the reports are untouched.
- [x] Secrets grep: no `sk-` in the diff.

**Not done here (GPU owner)**
- [ ] `cuda_fast_attn_v2_matches_v1` on a GPU, plus the two existing identity tests with the flag set.
- [ ] ncu (§9), A/B (§10).

## 9. ncu: what the GPU owner should capture first

Use the session of roofline §4.6, with the kernel filter extended to the v2 names:

```bash
ncu --target-processes all --replay-mode kernel --cache-control none --clock-control none \
  -k regex:'^fast_(keys|qk|softmax|pv)_g2?$' --launch-skip 30000 --launch-count 160 \
  --section SpeedOfLight --section MemoryWorkloadAnalysis --section Occupancy --section LaunchStats \
  --section WarpStateStats --section SourceCounters \
  --metrics gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,\
lts__t_sector_hit_rate.pct,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum,\
smsp__pcsamp_warps_issue_stalled_long_scoreboard,smsp__pcsamp_warps_issue_stalled_lg_throttle,\
smsp__pcsamp_warps_issue_stalled_mio_throttle,smsp__pcsamp_warps_issue_stalled_short_scoreboard,\
smsp__pcsamp_warps_issue_stalled_barrier,smsp__pcsamp_warps_issue_stalled_math_pipe_throttle,\
sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active,sm__warps_active.avg.pct_of_peak_sustained_active,\
launch__occupancy_limit_shared_mem,launch__occupancy_limit_registers,l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum,\
sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active \
  -o /tmp/ncu-attn-v2-<phase>
```

Run one boot with the flag off and one with it on, each with a C1 and a C6 wave (or one boot per arm if replay stalls the peer; `WW_HOP_FUSION_TIMEOUT_MS=600000`).

**Questions, in order:**
1. **Per-kernel `gpu__time_duration` at 10 and 37 rows, v1 against v2.** This is the gate before any A/B.
2. **qk / pv:** is v2 L2-bandwidth-bound (`lts__t_bytes` ÷ duration near the L2 peak) or barrier/latency-bound (`stalled_barrier`, `long_scoreboard`)?
   - If L2: the next lever is head-group sharing.
   - If latency: a deeper ring, or 32-dim qk chunks for 4 CTAs per SM.
3. **`launch__occupancy_limit_shared_mem`:** qk 3 / pv 6 CTAs per SM achieved (the carveout question, §4).
4. **`l1tex__data_bank_conflicts_pipe_lsu_mem_shared`:** ~0 expected (swizzles proven conflict-free in the model).
5. **keys:** `dram__bytes_read` ≈ rows × 512 × 584 B, plus sectors per request on the 8-byte loads, plus `long_scoreboard`.

## 10. A/B plan

1. **Identity first:** §7.1 on a GPU. Stop if any byte differs.
2. **ncu** (§9). Proceed only if v2 cuts the per-launch sum by ≥ 40 % at 37 rows and ≥ 30 % at 10 rows.
3. **Bracket C / X / C.** One boot per arm, one session at 600 W, a fresh prefix tier, `production.env` + `WW_STEP_TIMING=1 WW_MOE_STATS=0`, core dumps and the watchdog on.
   - **Arms:** C = an image built from this branch with the flag unset. X = C + `WW_FAST_ATTN_V2=1` (override.yml passes the bare key; check the env in `docker inspect`).
   - **Per boot**, with **2 samples per measured phase**:
     - prime;
     - C6 404k `tools/long_decode.py --clients 6 --output 768 --rounds 2`;
     - C1 404k `tools/long_decode.py --clients 1 --output 768 --rounds 2`;
     - 25k `tools/edit_scaling.py --clients 6 --waves 2 --vary 7`.
4. **Gates:**
   - **identity:** `rows[*].sha256` identical across C / X / C in every phase (`benchmarks/harness/analysis/compare_outputs.py`);
   - **stability:** no Xid, core or fatal line, watchdog silent; fills ≤ 1.05×;
   - **C1 404k:** step ≤ min(C, C′) − 0.5 ms (C–C spread is ~0.07 ms);
   - **C6:** `forward_ms` ≤ min(C, C′) − 2.0 (quote the ±8 % C6 tok/s band);
   - **25k:** within the C–C band;
   - **no collateral:** nothing else on the path worse by > 0.2 ms (C6) / 0.05 ms (C1).
5. **nsys gate:** one light-trace boot of X (`WW_NVTX=1`, `nsys-light.yml`, 6 s C6 + 2.5 s C1).

   ```bash
   python3 benchmarks/harness/analysis/nsys_idle_ledger.py <x.sqlite> --layers --pairs --json > /tmp/x-ledger.json
   python3 benchmarks/harness/analysis/nsys_path_families.py /tmp/x-ledger.json
   ```

   The family `attention core (fast_keys/qk/softmax/pv)` already matches the `_g2` names (prefix `fast_`).

   | Gate | C6 path | C1 path |
   |---|---|---|
   | **Requested** | 5.67 → **≤ 1.6 ms** (the request's "4.25" is the roofline's headroom figure, not the on-path figure) | 1.68 → **≤ 0.45 ms** |
   | Roofline §4.3 | ≤ 3.0 | ≤ 0.9 |
   | Stage A expectation (§6) | ~2.4–3.0 | ~0.75–0.95 |

   **Read the outcome this way:**
   - passing the §4.3 gate and not the requested one = stage A works, and head-group sharing / stage B is the next step;
   - failing §4.3 = the kernel is not the bottleneck in process, and ncu must explain why.

   Also `fast_qk_g2` ≤ 10 µs per launch at 10 rows (roofline §4.3).
6. **Promotion:** keep-gains rule. Then `production.env` (key), `gen_override.py` EXTRA → production key, override.yml, profile, engine.md, the `~/llm` template + `sync` ×2. Not on this branch.

## 11. Doubts and open questions

- **Not run on a GPU.** Bit-exactness is argued per operation and checked on a CPU model of the addressing. The model trusts the PTX ISA's `ldmatrix` fragment layout and `cp.async` semantics. Only the GPU test proves the silicon matches.
- **Conversion instruction.** v1's gather conversion compiles to `F2FP.BF16.F32.PACK_AB`, v2's mostly to `F2F.BF16.F32`. Both are RN-even, so values agree for all non-NaN inputs. NaN payloads are covered exhaustively by the test. If it reports a NaN-only diff in the keys slice, the difference is canonical-NaN vs payload-preserving. It is reachable only from a NaN in the KV cache (the packer saturates to finite), but it is still a byte difference: the fix would be to use v1's paired conversion (`__floats2bfloat162_rn`) in `nope_bits` / `rope_bits`.
- **qk occupancy** drops 5 → 3 CTAs per SM (shared memory). At C6 that is 2.6 waves instead of 1.6. Per CTA the work is far lighter, but a wave tail is possible. The 32-dim-chunk variant (4 per SM) is the fallback.
- **keys at C1** launches 200 CTAs on 188 SMs (one warp per key, 4 keys per warp). If its time is latency-dominated, 2 keys per warp (400 CTAs) may win. It is a single `constexpr` (`fast2::keys_per_warp`), and exactness does not depend on it.
- **The requested gate is likely too tight for stage A** (§6). The dominant remaining cost is L2 traffic from reading each key and V tile once per 16-head group (4×) and q once per key tile (10×).
  - The exact next step is one CTA per (key tile, row) covering all head groups: K staged once and q streamed per d-chunk; each (head, key) keeps its MMA lane and k order.
  - At C1 it halves the CTA count, so it may need 32-key tiles.
- **Softmax is unchanged.** Its 10-thread serial tile max and thread-0 prefix are latency, but any reorder of `fmaxf` over signed zeros or of the FP32 sums breaks exactness. It belongs to stage B, which must reproduce the order exactly.
