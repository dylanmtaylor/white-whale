<!-- status: promoted
conclusion: Attention core stage B-lite (head-group sharing), `WW_FAST_ATTN_V3`; live since r79 with min rows 16.
link: ../../benchmarks/reports/r79-exactness-v3-20261208.md
-->
# Attention core stage B-lite: `WW_FAST_ATTN_V3` (head-group sharing, 2026-12-07)

CPU-only engineering. No GPU, container or harness was touched. Branch `experiment/attention-core-b` from `main` (`3731f84`, production r75, where `WW_FAST_ATTN_V2=1` is in `production.env`). This is the "next candidate #1" of the [r75 report](../../benchmarks/reports/r75-kernel-levers-20261207.md) §7 ("head-group sharing … ~0.8 ms C6") and the step the [stage A doc](attention-core-v2-2026-12-07.md) §6/§11 names: one CTA per key tile covering all head groups, so K and V cross L2 once instead of four times.

**Status.**
- Built, default off: `WW_FAST_ATTN_V3=1` enables it, and nothing else does. It wins over `WW_FAST_ATTN_V2` (v3 reuses v2's gather, so V2 need not be set).
- New kernels `fast_qk_g3<G>` and `fast_pv_g3<G>` in `native/attention_fast_v3.cuh` (G = nheads / 16). `fast_keys_g2` (v2) and `fast_softmax_g` (v1) are reused unchanged. The scratch layout is unchanged.
- The v1 and v2 kernels are untouched: **all 81 pre-existing kernels of `attention.cu` have byte-identical SASS** before and after this branch (§6).
- The exactness argument is per kernel (§4). The CPU model `tools/check_attention_v2_fragments.py` now also models v3 (every operand register per head group, the ring protocol with hazard tracking, epilogue addresses, negative controls).
- The ignored GPU identity tests `cuda_fast_attn_v3_matches_v2` and `cuda_fast_attn_v3_matches_v1` are written but **not run** (no GPU here). They are the first thing the GPU owner runs.
- **Stage B fusion (`WW_FAST_ATTN_V3=2`) is not implemented:** with all heads in one CTA it does not fit, and with fewer heads per CTA it gives back the sharing (§5). `2` is rejected by the flag parser (stays off).
- Full CPU suite and `tests/run_moe_pressure.sh` pass.

## 0. Summary

| | v2 (production) | v3 (`WW_FAST_ATTN_V3=1`) |
|---|---|---|
| qk grid | (10 tiles, 4 groups, rows): one CTA per (64-key tile, 16 heads, row) | (10 tiles, 1, rows): one CTA per (64-key tile, row), all 4 groups |
| pv grid | (8 feature blocks, 4 groups, rows) | (8 feature blocks, 1, rows), all 4 groups |
| K reads from L2 (qk) | 4× per key (once per head group) | 1× |
| V reads from L2 (pv) | 4× per key per feature block | 1× |
| q | 16 heads × 512 BF16 resident per CTA (16 KB) | streamed: 64 heads × 64 dims per stage (8 KB), one chunk ahead in registers |
| Model L2 reads at 37 rows (qk + pv) | 145.5 + 121.3 = **267 MB** | 72.8 + 48.5 = **121 MB** (−55 %) |
| Shared memory | qk 32,768 B, pv 10,752 B | qk 32,768 B, pv 18,432 B |
| Registers / spills | qk 42, pv 38 / 0 | qk 80, pv 80 / 0 |
| CTAs per SM | qk 3 (smem), pv 6 (threads) | qk 3 (smem and registers), pv 3 (registers) |
| CTAs at C1 10 rows / C6 37 rows | qk 400 / 1,480; pv 320 / 1,184 | qk 100 / 370; pv 80 / 296 |

**Expected (estimate, §7):** attention core family on the C6 path **2.24 → ~1.4–1.6 ms**; C1 roughly flat (0.82 → ~0.7–0.85). The requested nsys gate is ≤ 1.5 ms at C6: reachable but not certain.

## 1. The head-group structure today (v2)

- 64 heads (32 on a TP half) in groups of 16: an `mma.m16n8k16` A operand is 16 rows, so "head lane" = head mod 16 and each group is a separate CTA (`blockIdx.y = head / 16`).
- **qk** (`fast_qk_g2`): CTA = (64-key tile, group, row), 8 warps × 8 keys. Each of the 4 group CTAs stages **the same 64 keys × 1 KB** through its own `cp.async` ring and converts its own 16 heads of q. So every selected/window key row (1 KB BF16, written by `fast_keys_g2`) is read from L2 4 times.
- **pv** (`fast_pv_g2`): CTA = (64 features, group, row). Each of the 4 group CTAs stages **the same V slice** (32 keys × 128 B per sub-tile) and its own 16 heads of P. V is read from L2 4 times per feature block.
- **softmax** (`fast_softmax_g`): one CTA per (head, row); unchanged.
- At 37 rows (cols 640): K = 37 × 640 × 1 KB = 24.25 MB, read 4× = 97 MB in qk (+ q 10 tiles × 37 × 128 KB = 48.5 MB); V 97 MB + P 8 × 3.03 MB = 24.3 MB in pv. The r75 one-pass ncu saw >100 MB of L2 reads per launch and 8–9 % issue utilisation.

## 2. v3 data flow and CTA layout

### 2.1 `fast_qk_g3<G>` (`native/attention_fast_v3.cuh`)

- **Grid** `(cols/64, 1, rows)` × 256 threads, `__launch_bounds__(256, 3)`. Warp w owns keys `p0 + 8w .. + 7` **for all G groups** (accumulators `c[G][4]`).
- **Ring:** two stages, each = K chunk (64 keys × 64 dims BF16, 8 KB) + q chunk (16G heads × 64 dims BF16, 2 KB × G). Eight 64-dim chunks.
  - K: 2 × 16-byte `cp.async.cg` per thread per chunk, chunk c of key r at `c ^ (r & 7)` (coalesced 128-byte rows).
  - q: thread `tid` owns float4 `i = tid + 256 j` (j < G) of each chunk: head `i / 16`, dims `chunk·64 + 4(i % 16) ..+3`. The FP32 loads for chunk + 1 are issued one iteration ahead into registers (`qr[G]`, `__ldg` float4; four scalar `__ldg` if q is not 16-byte aligned), converted with v1's `fast_bf_pair` and stored as 8-byte `st.shared`, chunk c of head h at `c ^ (h & 7)`.
- **Per chunk:** `cp.async.wait_group` (≤ 1 pending, 0 on the last) → `__syncthreads` → store q(chunk + 1) into the other stage and issue the FP32 loads of q(chunk + 2) → compute → `__syncthreads` → `cp.async` K(chunk + 2) into the stage just read.
- **Compute per 32 dims:** one `ldmatrix.x4` gives the warp's B fragments (keys `8w + r`, as v2); per 16 dims and per group one `ldmatrix.x4` gives A from q rows `16g + r + 8(m & 1)` (v2's address with the row offset 16g), then `fast_mma(…, c[g])`.
- **Epilogue:** for each g, head `16g + lane/4`, v2's `c · rsqrtf(dim)` stores to the same score addresses.

### 2.2 `fast_pv_g3<G>`

- **Grid** `(dim/64, 1, rows)` × 256, `__launch_bounds__(256, 3)`. Warp w owns features `f0 + 8w .. + 7` for all G groups (`c[G][4]`, `acc[G][4]`).
- **Ring:** two stages of V (32 keys × 64 features, one `cp.async` per thread, chunk c of key r at `c ^ (r & 7)`, as v2) and P (16G heads × 32 keys, rows padded to 80 B, one `cp.async` per thread at G = 4).
- **Per 32-key sub-tile:** (odd: load the tile's scales for all G groups before the wait) → wait → `__syncthreads` → (even: `c[g] = 0`) → one `ldmatrix.x4.trans` on V → per half and per group one `ldmatrix.x4` on P rows `16g + …` and `fast_mma(…, c[g])` → (odd: v2's 4 `fmaf` per group) → `__syncthreads` → refill.
- **Epilogue:** per group, v2's `bf16(acc / divisor)`.

### 2.3 Dispatch

- `fast_group_launch` (`native/attention.cu`): version 3 = `fast_keys_g2`, then `fast_v3_core<G>` (`fast_qk_g3<G>`, `fast_softmax_g` over `16G` heads, `fast_pv_g3<G>`), G = `nheads / 16` ∈ {1, 2, 3, 4} (production 4, TP half 2). `cols % 64 != 0` falls through to v1 as before.
- `fast_version()` = `ds4_attn_fast_version(V2, V3)`: 3 if `WW_FAST_ATTN_V3=1`, else 2 if `WW_FAST_ATTN_V2=1`, else 1. Both flags are read once (function-local statics). Both `ds4_attn_sparse_fast_group` and the TP `_heads` entry use it.
- Since the row threshold (§14) both entries call `fast_version_for(total)` = `ds4_attn_fast_version_rows(fast_version(), total, WW_FAST_ATTN_V3_MIN_ROWS)`: v3 drops to v2 for a launch below the threshold; unset/0 keeps the line above unchanged.
- `ds4_attn_sparse_fast_group_version` (test entry) accepts version 3; `ds4_attn_fast_group_plan` reports v3 grids and shared memory.
- Plain launches, no attribute calls, no host sync: decode-graph capture is unaffected.

## 3. Shared-memory budget (sm_120: 100 KB per SM, 1 KB reserved per CTA, 64K registers, 48 KB static limit)

| Layout considered | qk shared memory per CTA | CTAs/SM | K L2 reads | Verdict |
|---|---:|---:|---:|---|
| 1 × 4 groups, q resident (64 heads × 512 BF16 = 64 KB) + v2's K ring (16 KB) | 81,920 B (dynamic smem, needs an attribute call) | **1** | 1× | rejected: 8 warps per SM, 100 CTAs at C1 on 188 SMs, attribute call |
| 2 CTAs × 2 groups, q resident (32 heads = 32 KB) + K ring (16 KB) | 49,152 B | 2 | 2× | fallback, not needed |
| **1 × 4 groups, q streamed (chosen)**: 2 × (q 8 KB + K 8 KB) | **32,768 B** | **3** | **1×** | fits; same smem as v2 |

- **pv:** 2 × (V 4,096 + P 1,280 G) = 18,432 B at G = 4 (13,312 at G = 2). The 1 × 4 layout is cheap here because P is small.
- **Registers:** both kernels use 80 at G = 4 (qk: 16 accumulators + 16 FP32 q held a chunk ahead; pv: 16 accumulators + 16 partials + 8 scales). 80 × 256 × 3 = 61,440 ≤ 65,536, so 3 CTAs per SM for both; `__launch_bounds__(256, 3)` caps at 85. qk is limited by shared memory and registers equally (3 × 33 KB = 99 KB).
- **No split into 2 × 2 was needed.** The cost of streaming q is that q (128 KB FP32 per row) is still read once per key tile (10× per row), now the largest qk stream (48.5 of 72.8 MB at 37 rows). 128-key CTAs would halve it at the cost of half the CTAs (§11).

## 4. Exactness per kernel

The criterion is v2's: every output element (packed key, score, BF16 prob, scale, divisor, output) must see the same value-touching operations, in the same order, on the same operand bits. Which CTA computes a head and how often a tile crosses L2 does not touch values.

### 4.1 `fast_keys_g2`, `fast_softmax_g`

The same kernels with the same grids and arguments as in v2; the softmax grid is `(16G, rows)` = `(nheads, rows)`.

### 4.2 `fast_qk_g3`

- **The output element (head, key)** is lane-element `(head − 16g, key − p0 − 8w)` of warp w's accumulator `c[g]`. An `mma.sync` element depends only on its A row and B column, so co-computing other groups in other registers cannot change it.
- **A operand of group g:** `ldmatrix.x4` from q rows `16g + ah` of the current stage, where `ah = r + 8(m & 1)` and chunk `cc ^ r` are v2's (`(16g + ah) & 7 = r`, so the swizzle is v2's). The stored values are `fast_bf_pair` of the same FP32 elements as v2 and v1: lane `4i + j` holds (head `16g + i` / `+8`, dims `e + 2j ..` / `e + 8 + 2j ..`), exactly v1's `fast_bf_pair(a[0],a[1]), fast_bf_pair(b[0],b[1]), fast_bf_pair(a[8],a[9]), fast_bf_pair(b[8],b[9])` for `head = 16g + lane/4`. The unaligned-q fallback loads the same four elements as scalars: same values.
- **B operand:** the same key bits at (key `p0 + 8w + i`, dims `e + 2j ..`) as v2's per-warp ring; the K stage is now CTA-wide (row `8w + r`, swizzle `^ r`).
- **Order:** `c[g]` receives MMAs at d = chunk · 64 + kk + 16 · half for chunk 0..7, kk ∈ {0, 32}, half ∈ {0, 1}, i.e. d = 0, 16, …, 496, from 0, as v1/v2. The groups' MMAs interleave, but each accumulator is a separate register chain.
- **Epilogue:** `c[g][·] * rsqrtf(float(dim))` to `scores[(gt·64 + 16g + lane/4)·cols + p0 + 8w + 2(lane % 4)]` (+1, +8 cols): v2's with `head0 = 16g`.

### 4.3 `fast_pv_g3`

- **The output element (head, feature)** is lane-element of `acc[g]` for `g = head / 16` in warp `(feature − f0) / 8`.
- **B:** the same `ldmatrix.x4.trans` on the same V stage layout as v2 (shared by all groups).
- **A of group g:** `ldmatrix.x4` on P rows `16g + ah` (padded rows of 80 B), chunk `2·half + (m >> 1)`: v2's address with `head0 = 16g`. P stage row r holds `probs[(gt·64 + r)·cols + k0 ..]`, so row `16g + ah` is head `16g + ah`.
- **Order per group:** per 64-key tile t, `c[g] = 0` at sub-tile 2t, MMAs at keys 0/16 (sub-tile 2t) and 32/48 (2t + 1), then `fmaf(c, scales[row·tiles + t], acc)` with `row = gt·64 + 16g + lane/4` (and `row + 8`). Exactly v1's `j = 0, 16, 32, 48` then the `fmaf`.
- **Divisor and stores:** v2's `bf16(acc / divisors[row])` to `out + head·dim + f0 + 8w + 2(lane % 4)`.

### 4.4 Checked on the CPU (`tools/check_attention_v2_fragments.py`, `check_qk3` / `check_pv3`)

- Shared memory modelled as 2-byte element labels. **All labels are derived from the kernel's own global offset expressions** (`kg + r·dim + chunk·64 + 8c`, `q + (i >> 4)·dim + chunk·64 + 4(i & 15)`, `probs + r·cols + k0 + 8c`), stores use the kernel's swizzled addresses, `ldmatrix` follows the PTX ISA fragment layout.
- **Ring protocol:** the model executes the kernel's program order with a hazard tracker: `cp.async` writes land at the `wait_group` that retires their group; a read needs a `__syncthreads` after the landing or `st.shared`; a slot may not be rewritten in the phase it was read in, nor while a `cp.async` to it is in flight.
- **Result:** for G = 4, 2, 1 and 3, every warp (8) × group × MMA (32 qk / 40 pv) × lane (32): the operand registers carry the same labels in the same order as v1's global-memory operands for `head = 16g + lane/4`; pv's c resets and scale `fmaf`s (tile, rows) are at v1's positions; epilogue addresses match; every `ldmatrix` phase and every q store half-warp is bank-conflict-free.
- **Negative controls fail as expected:** K swizzle dropped, q swizzle dropped, group row offset dropped (qk and pv) → operand mismatch; either qk ring sync dropped → RAW / WAR hazard; pv refill sync dropped → WAR hazard.

### 4.5 What else could differ

| Item | Status |
|---|---|
| Read-only loads | `__ldg` / `cp.async.cg` of data written by earlier kernels in stream order; nothing is written and read in the same kernel |
| Uninitialised data | none: K/V rows `< cols`, P rows `< 16G ≤ nheads`, q heads `< 16G` |
| Floating point | same TU and flags (`-O3`, no fast-math); no adds next to the conversions or multiplies, so no new contractions |
| TP half (32 heads) | G = 2: q rows 0–31 of the half's q, score / prob / scale / divisor rows `gt·64 + 0..31` (the 64-head stride is kept), as v2 with `head0 ∈ {0, 16}` |

## 5. Stage B fusion (`WW_FAST_ATTN_V3=2`): not feasible here

The question: with all heads in one CTA, can qk → softmax → pv run in one kernel without the scratch round trip, keeping `fast_softmax_g`'s exact reduction order? **No, not within the shared-memory budget, and not without giving the sharing back.**

1. **The softmax needs every column of a head before any probability exists.** Its order per (row, head): tile maxima (serial `fmaxf` over 64 columns from −inf), a serial prefix max from −1e30 over the 10 tiles, `final = fmaxf(m, sink)`, then BF16 probs `expf(s − tile max)`, per-thread sums over `p = tid + 256j`, `warp_sum` tree, and thread 0 adding `expf(sink − final)` and the 8 warp partials in order. A fused CTA must therefore hold all 640 FP32 scores of each of its heads.
2. **pv's accumulation is a serial chain over the 10 tiles** (`acc = fmaf(c_t, scale_t, acc)` in t order), so each output must stream all 640 V rows through one CTA.
3. **Combined with head sharing**, one CTA would own all 64 heads × all 640 keys of a row: scores alone are 64 × 640 × 4 = **160 KB** (> 99 KB per SM), plus q, K/V rings and P. Infeasible.
4. **Per head group instead** (16 heads × 640 × 4 = 40 KB scores + q 16 KB + rings ≈ 75–90 KB, 1 CTA/SM): fits, but each group CTA again reads all K and V, i.e. exactly the 4× L2 re-read v3 removes, with 148 CTAs at C6 and 40 at C1 on 188 SMs.
5. **Clusters / DSMEM** (5–8 CTAs per row exchanging maxima, partial sums and P) could keep both, but the softmax's 256-virtual-thread sum order and pv's tile chain must then be emulated across CTAs; 640 columns are not a power-of-two split of the 8-feature-block pv grid. That is a multi-day design, not this change.
6. **"Last tile CTA does the row's softmax"** (an atomic counter per row in qk): exact if it emulates the 256-thread mapping per head, but one CTA then runs 64 heads' softmax serially (≈ 64 × 2–3 µs) — slower than the standalone kernel (~7 µs at C6 for all rows in parallel).

**What fusion could still gain:** the scores / probs round trip (6 + 3 MB at 37 rows, L2-resident) and one launch: ≤ ~0.3 ms C6. The softmax itself stays a separate kernel; making *it* faster with the same order (one CTA per row, 64 heads' tile-max chains in parallel, warps emulating virtual warps for the `warp_sum`) is the better next step and is independent of this branch.

## 6. SASS

**Tooling:** sm_120f, `nvcc -std=c++17 -O3 -arch=sm_120f -include native/release_trace.cuh -c native/attention.cu -Xptxas -v` (the TU as `build.rs` builds it); `cuobjdump -sass`; `benchmarks/harness/analysis/sass_count.py` (now also matches template instances, `fast_qk_g3<4>`).

**Untouched kernels:** all 81 kernels of the base TU (incl. `fast_keys_g`, `fast_qk_g`, `fast_softmax_g`, `fast_pv_g`, `fast_keys_g2`, `fast_qk_g2`, `fast_pv_g2`) have byte-identical SASS before and after (comparison with the anonymous-namespace hash normalised).

| Kernel | Registers | Spills / stack | Shared memory | CTAs/SM (limit) | Static: HMMA / LDSM / LDGSTS.128 / LDG q / BAR |
|---|---:|---|---:|---|---|
| `fast_qk_g2` | 42 | 0 / 0 | 32,768 | 3 (smem) | 4 / 6 / 6 / 1 × `LDG.128` + scalar fallback `LD.E` / 1 |
| `fast_qk_g3<4>` | 80 | 0 / 0 | 32,768 | 3 (smem, registers) | 16 / 18 (2 B + 16 A) / 6 / 12 × `LDG.E.128.CONSTANT` (3 sites × 4) + 48 scalar fallback / 2 |
| `fast_qk_g3<2>` (TP) | 69 | 0 / 0 | 24,576 | 3 | 8 / 10 / 6 / 6 / 2 |
| `fast_pv_g2` | 38 | 0 / 0 | 10,752 | 6 (threads) | 2 / 3 / 6 / — / 2 |
| `fast_pv_g3<4>` | 80 | 0 / 0 | 18,432 | 3 (registers) | 16 / 18 (2 × (1 T + 8)) / 8 / — / 4 (loop unrolled × 2 by ptxas) |
| `fast_pv_g3<2>` (TP) | 70 | 0 / 0 | 13,312 | 3 | 8 / 10 / 8 / — / 4 |

(G = 1 and 3 are instantiated for completeness: qk 53 / 77, pv 52 / 80 registers, 0 spills.)

**Global loads per key per head group (dynamic warp instructions):**

| | v2 | v3 (G = 4) |
|---|---:|---:|
| qk: K `LDGSTS.128` | 2 | 0.5 (2 per key for all 4 groups) |
| qk: q `LDG.128` | 1 | 1 (G per key, i.e. 1 per group) |
| **qk total** | **3** | **1.5** |
| qk L2 bytes per key per group | 1,024 (K) + 512 (q) | 256 (K) + 512 (q) |
| pv: V `LDGSTS.128` per key per group | 0.25 | 0.0625 |
| pv: P `LDGSTS.128` per key per group | 0.0625 | 0.0625 |
| **pv total** | **0.31** | **0.125** |
| pv L2 bytes per key per group (per 64-feature CTA) | 128 (V) + 32 (P) | 32 (V) + 32 (P) |

Shared-memory traffic per MMA is unchanged for A (one `ldmatrix.x4` per MMA); one B `ldmatrix.x4` now feeds 8 MMAs (2 halves × 4 groups) in both kernels, against 2 in v2.

## 7. Expected effect (estimates, to be replaced by ncu)

Per owner layer, from the r75 per-launch times (C6 37 rows: qk 19.1 µs, pv 22–26 µs; C1 10 rows: keys 4.9, qk 6.7, pv 6.7 µs):

| Kernel | C6 v2 (µs) | L2 bytes v2 → v3 | C6 v3 (µs) | C1 v2 → v3 (µs) | Reasoning |
|---|---:|---|---:|---|---|
| keys | ~5–8 | unchanged | same | 4.9 | same kernel |
| qk | 19.1 | 145.5 → 72.8 MB | ~10–12 | 6.7 → ~5–7 | half the bytes; 370 CTAs = 0.66 waves at 3/SM; per-warp MMA chain depth unchanged (32) with 4 independent chains |
| softmax | ~7 | unchanged | same | ~2 | same kernel |
| pv | 22–26 | 121.3 → 48.5 MB | ~10–13 | 6.7 → ~5–7 | 2.5× fewer bytes; 296 CTAs, one wave |
| **Family on the C6 path (40 layers)** | **2.24 ms** | | **~1.4–1.6 ms** | **0.82 → ~0.7–0.85 ms** | |

- C6 untraced gain (× 0.85): **~0.55–0.7 ms** of `forward_ms`. C1: within noise to −0.1 ms.
- **The C1 risk:** qk drops from 400 to 100 CTAs and pv from 320 to 80 at 10 rows (half the SMs idle). Per CTA the serial depth is v2's (8 chunks, 32-MMA chains, same ring depth); the extra work per warp is 4 independent chains, so latency per CTA should grow little. If ncu shows C1 slower, see §11.

## 8. Tests

| Test | Kind | What it proves | Result here |
|---|---|---|---|
| `fast_attn_v3_flag_accepts_only_one` | CPU | Only `"1"` enables v3 (unset, empty, `0`, `2`, `3`, `11`, `true`, padded → off) | pass |
| `fast_attn_version_resolution` | CPU | (V2, V3) → 1 / 2 / 3 / 3: v3 wins, both off = v1 | pass |
| `fast_attn_v3_plan_shares_head_groups_and_fits_sm120` | CPU | cols 64–1,024, rows 1–128, heads 16/32/48/64: keys and softmax grids = v2's; qk `(tiles, 1, rows)`, pv `(8, 1, rows)`; CTAs × groups = v2's; smem `2(2048G + 8192)` / `2(4096 + 1280G)`, ≤ 48 KB static, 3 CTAs/SM fit 100 KB; version 0/4 and malformed shapes rejected | pass |
| v2 tests (`fast_attn_v2_*`, `fast_group_scratch_layout_is_ordered`) | CPU | unchanged behaviour | pass |
| `tools/check_attention_v2_fragments.py` | CPU model | v2 checks as before + `check_qk3` / `check_pv3` for G = 4/2/1/3 + 7 negative controls (§4.4) | pass |
| `cuda_fast_attn_v3_matches_v2` | **GPU, ignored** | §8.1 | **not run** |
| `cuda_fast_attn_v3_matches_v1` | **GPU, ignored** | the same against v1 directly | **not run** |
| Full CPU suite (`cargo test --release --locked --features recipe-prefill,flashinfer-prefill`) | CPU | no regression | **305 + 10 passed, 0 failed** (89 + 1 ignored) |
| `env -u SHELLOPTS bash tests/run_moe_pressure.sh <libds4.a>` | CPU (no visible GPU) | no regression | **exit 0** |

### 8.1 `cuda_fast_attn_v3_matches_v2`

- **The v2 identity test body is now a helper,** `fast_attn_versions_identical([reference, candidate])`, called by `cuda_fast_attn_v2_matches_v1` with `[1, 2]` (behaviour unchanged) and by the v3 tests with `[2, 3]` / `[1, 3]`.
- **Inputs (inherited):** 202,076 ratio-2 compressed rows (404k-like) + 1,024 exhaustive rows (all 65,536 fp8 code × exponent pairs incl. NaN codes, exponent 0 and 255; all 65,536 BF16 rope patterns); cases 1 row; 6 / 36 / 48 rows (six sessions: widths 512/512/448/384/512/320, the exhaustive session, `current` misaligned by 2 B, **q misaligned by 4 B (v3's scalar q path)**, cache base misaligned, a left-padded window at position 70); 128 rows (64 + 64, the second on the exhaustive rows); −1 picks throughout. Each case at **64 heads (G = 4) and 32 heads (G = 2)**.
- **Comparison:** identically pre-filled scratch and NaN outputs with a 4,096-float canary tail; bit-compared per slice (keys, FP32 scores, BF16 probs, per-tile scales, divisors: all softmax / LSE state; this path exports no separate LSE) and every output float including the canary; finite reference outputs on regular sessions; nothing written past `nheads`.

**Command (GPU owner):**

```bash
CUDA_HOME=/usr/local/cuda WW_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff \
WW_TEST_DEVICE=0 cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
  cuda_fast_attn_v3_matches -- --ignored --nocapture --test-threads=1
```

Also re-run `cuda_grouped_sparse_fast_matches_per_session` and `cuda_tp_head_split_attention_matches_single_gpu` with `WW_FAST_ATTN_V3=1`: they exercise v3 through the production entry points against the per-session (v1) kernels.

## 9. REVIEW-CHECKLIST (self-audit)

**Default path**
- [x] Flag unset, empty or not exactly `1`: `fast_version()` returns v2's choice (`WW_FAST_ATTN_V2`), exactly as before. Both flags are function-local statics.
- [x] v1 and v2 kernels byte-identical in SASS (all 81 base kernels).
- [x] `fast_group_launch`'s v1 and v2 branches unchanged; the v3 branch is checked first and only for `version == 3`.
- [x] No Rust-side behaviour change: test externs, a new test file and a refactor of the v2 identity test into a helper (same body, version pair as an argument).

**v3 path**
- [x] Same scratch slices (`FastWorkspace` unchanged); no allocation, arena or pool interaction; no poison boot needed (optional).
- [x] Capture-safe: plain launches; static shared memory ≤ 48 KB, no `cudaFuncSetAttribute`.
- [x] `cols % 64 == 0` guaranteed by `FastWorkspace`; otherwise v1 (as v2).
- [x] Every `cp.async` source and destination 16-byte aligned: K/V rows 1 KB-strided from a 256-byte-aligned slice; P rows `cols × 2` B with `cols % 64 = 0`; shared arrays `__align__(128)`. q `float4` loads only if q is 16-byte aligned (scalar otherwise).
- [x] Ring protocol (modelled, §4.4): two prologue groups; each iteration waits for ≤ 1 pending (0 on the last); qk: sync → q store into the other stage (last read one iteration earlier) → compute → sync → K refill; pv: v2's protocol.
- [x] `ldmatrix` / `cp.async` asm carry `"memory"` clobbers (shared helpers from `fast2`).
- [x] Registers 80 / 0 spills / `__launch_bounds__(256, 3)`.
- [x] TP launch (32 heads, G = 2) covered by the identity test and the plan test.
- [x] Flag in `gen_override.py` EXTRA (bare key); `override.yml` regenerated with the script (+1 line). `production.env`, `deploy/`, TODO.md, the ledger and the reports untouched.
- [x] `docs/engine.md` row added after `WW_FAST_ATTN_V2`.
- [x] Secrets grep: no `sk-` in the diff.
- [x] Files touched: `native/attention_fast_v3.cuh` (new), `native/attention.cu` (include + dispatch only), `src/attention_fast_v2_tests.rs` (helper refactor), `src/attention_fast_v3_tests.rs` (new), `src/attention.rs` (one `include!`), the tool / harness / docs files above. Not touched: `native/dense.cu`, `native/moe.cu`, the v1/v2 kernels.

**Not done here (GPU owner)**
- [ ] `cuda_fast_attn_v3_matches_v2` / `_v1`, plus the two production-entry identity tests with `WW_FAST_ATTN_V3=1`.
- [ ] ncu (§10), A/B (§11), nsys gate.

## 10. ncu: what to confirm first

One-pass metric set (r75: multi-pass replay cannot back up ~95 GiB per GPU), kernel filter extended to v3. If ncu reports more than one pass for this list, split it into separate one-pass sessions (time + `lts__t_bytes` first):

```bash
ncu --target-processes all --replay-mode application --cache-control none --clock-control none \
  -k regex:'^fast_(keys|qk|softmax|pv)_g[23]?' --launch-skip 30000 --launch-count 160 \
  --metrics gpu__time_duration.sum,lts__t_bytes.sum,lts__t_sectors_srcunit_tex_op_read.sum,dram__bytes_read.sum,\
sm__warps_active.avg.pct_of_peak_sustained_active,sm__inst_executed.avg.per_cycle_active,\
sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active,launch__occupancy_limit_shared_mem,\
launch__occupancy_limit_registers,launch__grid_size,l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum \
  -o /tmp/ncu-attn-v3-<phase>
```

**Questions, in order:**
1. `gpu__time_duration` of `fast_qk_g3` / `fast_pv_g3` against `fast_qk_g2` / `fast_pv_g2` at 10 and ~37 rows. **Gate before any A/B:** qk + pv per launch pair ≥ 30 % lower at ~37 rows, and not higher at 10 rows.
2. `lts__t_bytes` per launch: expected ≈ 73 MB (qk) and ≈ 49 MB (pv) at 37 rows (v2 ≈ 146 / 121). If v3's bytes drop but time does not, the kernels are latency-bound: see §11's knobs.
3. `launch__occupancy_limit_shared_mem` / `_registers` = 3 for both v3 kernels; `sm__warps_active` (expect ~24 warps per busy SM).
4. `l1tex__data_bank_conflicts_pipe_lsu_mem_shared` ≈ 0 (the model proves `ldmatrix` and q stores conflict-free).

## 11. A/B plan

1. **Identity first:** §8.1 on a GPU. Stop if any byte differs.
2. **ncu** (§10) with its gate.
3. **Bracket C / X / C** (one boot per arm, one session at 600 W, a fresh prefix tier, `production.env` + `WW_STEP_TIMING=1 WW_MOE_STATS=0`, core dumps and the watchdog on). **2 samples per measured phase** (cap):
   - **C** = an image built from this branch, production env (`WW_FAST_ATTN_V2=1`, `WW_FAST_ATTN_V3` unset);
   - **X** = C + `WW_FAST_ATTN_V3=1` (override.yml passes the bare key; check `docker inspect`);
   - per boot: prime; C6 404k `tools/long_decode.py --clients 6 --output 768 --rounds 2`; C1 404k `tools/long_decode.py --clients 1 --output 768 --rounds 2`; 25k `tools/edit_scaling.py --clients 6 --waves 2 --vary 7`.
4. **Gates:**
   - **identity:** `rows[*].sha256` identical across C / X / C in every phase (`benchmarks/harness/analysis/compare_outputs.py`);
   - **stability:** no Xid, core or fatal line, watchdog silent; fills ≤ 1.05×;
   - **C6:** `forward_ms` ≤ min(C, C′) − 0.5 (quote the ±8 % C6 tok/s band);
   - **C1 404k:** step ≤ max(C, C′) + 0.05 ms (must not regress; a gain is a bonus);
   - **25k:** within the C–C band or better;
   - **no collateral:** nothing else on the path worse by > 0.2 ms (C6) / 0.05 ms (C1).
5. **nsys gate:** one light-trace boot of X (`WW_NVTX=1`, `nsys-light.yml`, 6 s C6 + 2.5 s C1):

   ```bash
   python3 benchmarks/harness/analysis/nsys_idle_ledger.py <x.sqlite> --layers --pairs --json > /tmp/x-ledger.json
   python3 benchmarks/harness/analysis/nsys_path_families.py /tmp/x-ledger.json
   ```

   The family `attention core (fast_keys/qk/softmax/pv)` matches the v3 names (prefix `fast_`). **Gate: C6 path 2.24 → ≤ 1.5 ms**; C1 path ≤ 0.82 ms.
6. **Promotion** (not on this branch): keep-gains rule; then `production.env`, `gen_override.py` EXTRA → production key, override.yml, profile, engine.md, the `~/llm` template + `sync` ×2.

**Tuning knobs if ncu disappoints** (each keeps the identity proof; only the ring / tile shape changes):
- **C1 latency** (100 / 80 CTAs at 10 rows): 32-key qk tiles with 4 warps (128 threads; 200 CTAs at 10 rows; q read 20× per row) or a 3-stage ring at 48 KB (2 CTAs/SM).
- **qk q bytes** dominate at C6: 128-key tiles halve them (q 48.5 → 24 MB) at half the CTAs.
- **pv occupancy:** 3 CTAs/SM by registers; `__launch_bounds__(256, 4)` would force ≤ 64 registers (risk of spills; measure).

## 12. Doubts and open questions

- **Not run on a GPU.** Exactness is argued per operation and checked on a CPU model whose labels come from the kernel's own address expressions; the model trusts the PTX ISA `ldmatrix` fragment layout and `cp.async` semantics. Only the GPU test proves the silicon.
- **Gate margin:** the ≤ 1.5 ms C6 gate needs qk and pv to scale with their L2 bytes. If they are latency-bound (the r75 ncu showed 8–9 % issue utilisation for the v1 kernels; v2's stalls were never measured), the gain is smaller, ~1.6–1.8 ms.
- **C1 may not improve** and could regress slightly: 4× fewer CTAs at 10 rows, each with 4× the MMAs per warp (independent chains) and two `__syncthreads` per chunk instead of v2's per-warp `__syncwarp` ring in qk.
- **q is now the largest qk stream** (read once per 64-key tile). Not changed here to keep the CTA count up.
- **Registers 80** in both kernels; pv drops from 6 to 3 CTAs per SM. Its grid (296 CTAs at C6) fits one wave either way.
- **The softmax stays a separate kernel** (§5); it is now ~7 of the remaining ~35 µs per layer at C6 and the natural next exact item (an order-preserving one-CTA-per-row rewrite, independent of the fusion).

## 13. MERGE-NOTES (candidate/r77, 2026-12-07)

`candidate/r77` = origin/main 3731f84 + `experiment/attention-core-b` (a535c8c) + `experiment/scorer-epilogue` (9f9e4cf) + `experiment/dense-grouped-launches` (8cc0507) + `experiment/expert-epilogue` (0cc3743), merged in that order. All four default off.

Manual resolutions (the only conflicts were the `EXTRA` line in `benchmarks/harness/gen_override.py`, three times):

- **`gen_override.py` EXTRA:** sorted union, no duplicates: main's 109 keys + `WW_FAST_ATTN_V3`, `WW_INDEX_SCORE_EPILOGUE`, `WW_DENSE_GROUPED`, `WW_HEAD_TOKEN_TILES`, `WW_STABLE_DOT_WS_R`, `WW_STABLE_DOT_WS_TB`, `WW_DRAFT_EXPERT_GROUP`, `WW_EXPERT_EPILOGUE_FUSE` (117). No branch removed a key; keys r75 promoted into `production.env` stay out of EXTRA (all branches forked after that commit). `override.yml` regenerated by the script after each merge (153 production, 112 experimental) and byte-identical on rerun.

Auto-merged, checked by hand:

- **`docs/engine.md`:** every branch's row present exactly once (8 new rows).
- **`src/attention.rs`:** attention-core-b's `include!("attention_fast_v3_tests.rs")`, scorer-epilogue's mode 6/7 helpers (`index_score_epilogue`, `with_score_epilogue`, `cp_score_mode`, `index_score_mode`) and tests, and dense-grouped's `append_source`, `select`, `forward_group`, `forward_group_tp`, `apply_span` are byte-identical to the owning branch's version (no other branch touches them). Call counts unchanged vs main: 10 `ds4_attn_sparse_fast_group[_heads]` calls, 4 `index_score_mode` calls; `grouped_index_projections` runs once per `forward_group` / `forward_group_tp` before the span loop, each `apply_span` takes its span's `pre_index` once. No dropped or duplicated calls.
- **Single-owner files** (`native/attention.cu` fast-group dispatch with v3 precedence, `attention_fast_v3.cuh`, `attention_score.cuh` incl. `multirow_shape`, `dense.cu`, `dense_grouped.cu/.cuh`, `mxfp8.cuh`, `runtime.rs`, `moe.cu`, `moe.rs`, `draft.rs`, `decode_arena_v2.rs`, `tests/moe_pressure.cu`, `run_moe_pressure.sh`, nsys analysis scripts, `sass_count.py`, `tools/check_attention_v2_fragments.py`): identical to the owning branch. A line-multiset check (main + every branch's added − removed lines) matches HEAD for every changed file except the regenerated EXTRA line.

CPU verification: `cargo test --release --locked --features recipe-prefill,flashinfer-prefill` 315 + 10 passed (main: 302 + 10), 96 + 1 ignored (main: 87 + 1), warnings identical to main (11 bin + 4 test, same list); `run_moe_pressure.sh` exit 0 in all modes; `python3 -m unittest discover -s tests` 51 OK; `check_attention_v2_fragments.py` passes. No GPU test has run on the merged tree.

## 14. Row threshold (`WW_FAST_ATTN_V3_MIN_ROWS`)

**Why.** r77 (`benchmarks/reports/r77-warm-kernels-20261207.md`) measured `WW_FAST_ATTN_V3=1` at C6 `forward_ms` −0.44 / −0.53 ms and 25k +1.4 / +1.3 %, but C1 +0.08 / +0.10 ms, failing the C1 gate (§11, ≤ +0.05). §12 predicted it: v3 launches 4× fewer qk / pv CTAs, and at C1's ~7–10 rows (1 + `WW_SPEC_K_SOLO` 9) that is 100 / 80 CTAs on 188 SMs. At C6 (~36 rows) v3's grid still fills the GPU and its L2 saving wins.

**What.** `WW_FAST_ATTN_V3_MIN_ROWS=<n>` (decimal 0–4096; default unset = 0 = no threshold = v3 at every launch, today's semantics). With v3 selected (`WW_FAST_ATTN_V3=1`), each grouped launch picks its kernel from its own row count `total`:

| `total` (rows) | n unset / 0 | n = 16 | n = 32 |
|---|---|---|---|
| 1, 8 | v3 | v2 | v2 |
| 16 | v3 | v3 | v2 |
| 36, 48 | v3 | v3 | v3 |

- Exact either way: v2 and v3 are both bit-identical to v1 (§4, `cuda_fast_attn_v3_matches_v2` / `_v1`), so mixing them across launches, layers or steps cannot change an output.
- The threshold never turns v3 on by itself and never touches v1 / v2 selections (`ds4_attn_fast_version_rows(version, rows, n)` returns `version` unless `version == 3 && n > 0 && rows < n`).
- Per launch: both production entries (`ds4_attn_sparse_fast_group`, the TP `_heads` entry) decide from that launch's `total`; the explicit-version test entry is unaffected.
- Runtime-switchable (force cell `fast_attn_v3_min_rows_forced`, -1 = environment, setter `ds_set_flag_fast_attn_v3_min_rows`), like `WW_FAST_ATTN_V3` (class A, runtime-flags doc §3), so a warm bracket can sweep it. The boot parse is `ds4_attn_fast_v3_min_rows_parse` (invalid = 0); the runtime validator accepts only 0–4096 and the Rust encoding is tested against the native parse.
- Not on the decode arena v2 allow-list, and neither is `WW_FAST_ATTN_V3` (the core's scratch is the per-device `Buffer`); the arena audit accepts every value of both (tested).
- `/metrics`: `fast_attn_v3_launches`, `fast_attn_v2_launches` (host counters of grouped launches per version, incremented at issue; a captured decode graph counts once at capture, not per replay). The warm bracket diffs them per phase: with n = 16 or 32 the C1 phase should show v3 ≈ 0 and the C6 phase mostly v3 (`warm_bracket.py` keeps `fast_attn_*` in each phase's `counters`). The TP head-split path issues two launches per layer (peer + home), so it counts 2 per layer. Under `WW_DECODE_GRAPH` (off in production; runtime changes are refused there) the graph tail launches over the padded bucket, so the threshold compares against the bucket row count, fixed at capture.

**Choosing n.** C1 runs 10 rows (`WW_SPEC_K_SOLO=9`); C6 runs up to 6 × (1 + `WW_SPEC_K` 5) = 36 rows, fewer when the confidence gate trims drafts or sessions finish. 16 splits them with margin; 32 is the stricter arm and checks whether partly-trimmed C6 steps (17–31 rows) prefer v2. Anything ≤ 10 would keep C1 on v3.

**Tests (CPU).** `attention::tests::fast_attn_v3_row_threshold_dispatch` (rows 1/8/16/36/48 at n = 0/16/32; v1 / v2 untouched), `fast_attn_v3_min_rows_parse_matches_the_flag_encoding`, `runtime_flags::tests::native_setters_override_and_restore` (the force cell through `ds4_attn_fast_version_for_rows`, restore to boot), plus the registry tests (`every_flag_accepts_...`, `encodings_match_...`, `the_arena_audit_...`). No GPU test is needed for exactness beyond §8.1 (no kernel changed); the first GPU run should still hash-compare.

**A/B plan (warm bracket, one boot).** Image built from `experiment/admin-switch-v3-threshold`, production env (`WW_FAST_ATTN_V3` unset at boot, `WW_ADMIN_FLAGS` unset = on):

```bash
WW_IMAGE=<image of this branch> PRIME=warm PHASES=pre,c6,c1,25k STOP_PRODUCTION=1 CORES=1 WATCHDOG=1 \
  env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh \
  C X1:WW_FAST_ATTN_V3=1,WW_FAST_ATTN_V3_MIN_ROWS=16 X2:WW_FAST_ATTN_V3=1,WW_FAST_ATTN_V3_MIN_ROWS=32 C
```

Gates (2 samples per measured phase, the cap):
- **identity:** `rows[*].sha256` identical across C / X1 / X2 / C in every phase;
- **C1 404k:** step not worse than the controls (≤ max(C, C′); the r77 v3 cost was +0.08 / +0.10 ms);
- **C6 404k:** `forward_ms` ≤ min(C, C′) − 0.4 ms;
- **25k:** ≥ the controls;
- **dispatch check:** per phase, `fast_attn_v3_launches` delta ≈ 0 in C1 and dominant in C6 for X1.

Expected: C6 keeps v3's ~−0.5 ms and 25k its +1.3 %, C1 stays on v2 (control timing). If X1 and X2 tie, prefer 16 (more C6 steps on v3). Promotion (not on this branch): `WW_FAST_ATTN_V3=1` + `WW_FAST_ATTN_V3_MIN_ROWS=<n>` into `production.env`, then the usual override / profile / engine.md / `~/llm` template steps.

**Result (r79, 2026-12-08, [report](../../benchmarks/reports/r79-exactness-v3-20261208.md)).** Warm bracket on `tp2-r79-cand-20261208` with the r79 env (cuBLAS workspace 32), `PHASES=pre,c6,c1,25k,needle`:

| Arm | C1 step ms | C6 `forward_ms` | 25k tok/s | v3 / v2 launches C1 | v3 / v2 launches C6 |
|---|---:|---:|---:|---|---|
| C | 18.69 | 37.71 | 738.6 | 0 / 14,760 | 0 / 23,800 |
| n = 16 | **18.66** | **37.28** | **747.1** | 0 / 14,760 | 18,320 / 5,520 |
| n = 32 | 18.74 | 37.48 | 745.2 | 0 / 14,760 | 11,760 / 12,120 |
| C | 18.75 | 37.69 | 737.7 | 0 / 14,760 | 0 / 23,920 |

n = 16 passes every gate (C6 −0.41 ms, C1 below both controls, 25k +1.2 %, hashes identical); n = 32 misses the C6 gate (−0.21), as expected from its trimmed steps. Cold nsys gate (GC / GX1 / GCC): attention family on the C6 path 1.75 / **1.46** / 1.72 ms (gate ≤ 1.5; the 2.24 baseline of §11 was before r77's promotions). **Promoted:** `WW_FAST_ATTN_V3=1` + `WW_FAST_ATTN_V3_MIN_ROWS=16`, image `tp2-r79-20261208`.

