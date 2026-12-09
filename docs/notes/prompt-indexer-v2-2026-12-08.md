<!-- status: promoted
conclusion: Prompt indexer kernels (`WW_PROMPT_INDEX_V2`); mode 8 live since r82.
link: ../../benchmarks/reports/r82-prefill-kernels-20261208.md
-->
# Prompt indexer v2 (`WW_PROMPT_INDEX_V2`, 2026-12-08)

> **Measured and deployed (r82, 2026-12-08, [report](../../benchmarks/reports/r82-prefill-kernels-20261208.md) §2, §5.1).** GPU identity passed for both modes and both
> selections (156,270,592 picks, 270,385,828 scores = mode 3); the peer pack test passes with `=1` / `=2`. Cold prime
> 187.5 s (mode 9) / 185.9 s (mode 8) vs controls 204.7–205.6; indexer family 147 / 157 → 48 / 55 ms per chunk per GPU
> at ~210k (nsys, updated `nsys_prefill.py` on both captures); `ib_rfinish` max 14.9 µs (no rescan at prime shapes);
> 505k −4 to −5 s; all hashes identical. Production: `WW_PROMPT_INDEX_V2=1` (mode 8). The text below is the
> pre-measurement design.

CPU-only implementation. No GPU, container or harness was used (another agent owned the GPUs). Branch
`experiment/prompt-indexer-kernels` from `main` `79580a7` (production r79 code). The flag is default off; unset, every
prompt index tile takes today's path, and all 91 pre-existing kernels of `native/attention.cu` compile to the same SASS
as on `main` (§6). **The GPU identity test is written but not run.**

**What landed:** lever (a) + (c) of the brief as one path: dense prompt index tiles run an FP8 multi-row scorer with
the decode relay epilogue, then the radix top-512 (`WW_INDEX_SELECT_RADIX`'s kernels) with the causal ids computed in
place, in tiles ~3.7–4.6× taller at the same workspace. Lever (b) (split the indexer across both GPUs) **is already in
production**: `WW_TP2_INDEX=1` alternates a chunk's index tiles between owner and peer (§2.3); nothing to add. Lever
(d) (ids / chronological kernels) is folded into v2 (no ids array; the chronological sort is inside `ib_rfinish`).

## 1. Per-chunk indexer breakdown (r79 production)

Source: the r80 control capture `/tmp/r80/nsys/CN-p100.sqlite` (production r79 image and env, six-client 404k prime,
8 s at +100 s, 7.9 chunks, positions 196–233k; `XN-p100` agrees within 4 %). **The r78 captures (`/tmp/r78/nsys`) are
gone**, so 52k and 381k are modelled (§1.2) and checked against r78's measured family totals and against the r80 C1
`prefill-timing` log (`prefill_timing.py`, `results/agents/r80-20261208/C1.server.log.gz`). Scripts:
`/tmp/pi-scripts/idx.py`, `idx2.py`, `blocks.py`, `grids.py` (not committed; they only aggregate the sqlite).

### 1.1 Measured at 218k (ms per chunk per GPU; launches per chunk)

| Kernel group | GPU 0 (owner) | GPU 1 (peer) | Launches / chunk / GPU | µs per launch |
|---|---:|---:|---:|---:|
| scorer `score_mma_keys<true,false>` (mode 3, FP8 m16n8k32) | **85.1** | **88.2** | 1,036 | 82 / 85 |
| select: `sample_threshold<8>` | 18.3 | 17.6 | 1,036 | 17.6 |
| select: `finish_compact_top` | 12.9 | 12.7 | 1,036 | 12.4 |
| select: `collect_above_threshold` | 8.4 | 8.2 | 1,036 | 8.1 |
| select: `select_tile` (3 rescue passes, all early-exit) | 5.6 | 5.6 | 3,107 | 1.8 |
| select: `materialize_rescue_ranks` (early-exit) | 4.0 | 4.0 | 1,036 | 3.9 |
| select: `chronological_ids<512>` | 3.9 | 4.5 | 1,036 | 3.8 |
| `index_ids` | 4.2 | 4.1 | 1,036 | 4.0 |
| `prepare_index_fp8` | 1.4 | 1.1 | 1,036 | 1.4 |
| peer `stage_index_inputs` (q, w pulled over P2P) | – | 8.1 | 1,033 | 7.8 |
| **total** | **143.8** | **154.1** | ~11.4k | |

- **Three index layers per chunk, not four:** the prime's chunks skip the decoder (`skip_decoder`, 566 of 813 chunks
  in the r80 C1 log), so only the ratio-2 owner layers 2, 8 and 14 select. Layer 20 (ratio 1, writes the candidate
  blocks) and the filtered layers 24–36 run only in the 247 chunks before a checkpoint / the last chunk. No
  `rank_blocks` and no 220k-wide score launch appear in the capture. Each index layer is one ~48–55 ms block of back to
  back kernels on each GPU (`blocks.py`: 342 / 341 tiles per GPU per layer, kernel time ≈ block span).
- **Tiling:** `INDEX_CALL_POSITIONS = 2,097,152` positions per call → 18 rows (17 at the end) × 104–123k keys at 218k;
  683 tiles per layer, alternating owner / peer. Score launch: grid (409–480, 18) = 7.4–8.6k CTAs of 256 threads (256
  keys per CTA, one CTA row per query row: every row re-gathers the same keys). The sampled selection's sort / finish /
  chronological kernels are grids of **18 CTAs** on 188 SMs: latency-bound, ~17 µs regardless of the work.
- **Scorer throughput:** 194 / 187 TFLOP/s (rows × keys × 32 heads × 128 × 2 over kernel time), **25–28 % of the FP8
  practical peak** (702–779 TFLOP/s cuBLAS, `kernel-roofline-r73` §peaks); the decode scorer was at 26 % of BF16.
- **Split:** scorer 59 % / selection + ids + prepare 41 % of the owner's indexer time. Copies: none on the critical path
  (the peer's key mirror is incremental, ~0.8 MB per layer; picks are written in place over P2P by the peer's
  `chronological_ids`); the peer's `stage_index_inputs` is P2P-bound (~38 GB/s).
- Note: `nsys_prefill.py`'s `indexer` family missed `select_tile`, `materialize_rescue_ranks`, `index_ids` and
  `prepare_index_fp8` (r78's 132 / 142 ms at 218k); this branch adds them and the v2 kernels (141.1 / 151.7 on the same
  capture).

### 1.2 Per-tile model and the other positions

Per tile today: score ≈ 41.4 ps × rows × width (82 µs at 2 M positions), plus ~57 µs of selection, ids and prepare
that do not shrink with the tile (each tile is ~2 M positions at every position). Tiles per GPU per chunk = 3 layers ×
⌈12,288 / ⌊2,097,152 / max_len⌋⌉ / 2.

| Position (ratio-2 keys) | rows / tile | tiles / GPU / chunk | model ms / chunk / GPU | r78 measured (family) |
|---|---:|---:|---:|---:|
| 52k (~29k keys) | 65 | 285 | 38 (score 22, rest 16) | 36 / 44 |
| 218k (~110k) | 18 | 1,025 | 143 (score 85, rest 58) | 132 / 142 (143.8 / 154.1 all kernels) |
| 381k (~196k) | 10 | 1,843 | 256 (score 151, rest 105) | 243 / 259 |

The host `attention` phase (r80 C1) grows 116 → 352 ms from the 0–64k to the 320–384k bucket, the same slope. Over
the prime: ~26 s of indexer per GPU (r78: 25 / 27 s), ~60 % scorer.

## 2. Plan per lever (expected seconds on the ~204 s prime)

### 2.1 (a) Scorer: FP8 multi-row + relay epilogue — built (`score_fp8_rows`)

The prompt runs **mode 3** (`WW_PREFILL_INDEX_FP8=1`: E4M3 queries × power-of-two scale, `mma.sync m16n8k32 e4m3`),
not the decode modes 5–7 (BF16 m16n8k16). Modes 5–7 cannot be reused as they are: their BF16 products are a different
output class. The new kernel is mode 3 per (row, key) with the decode work's two changes: one 16-key A tile per warp
loaded once into registers (raw E4M3 words: no conversion at all) and scored against every row of its CTA (≤ 8 rows,
4,368 B of shared memory each), and mode 6's quad-relay epilogue (6 shuffles per row and tile instead of the shared
transpose and 32 dependent shared loads). Mode 4 (`score_batched_mqa`, 4 queries per CTA, the shared transpose,
`WW_PREFILL_BATCHED_MQA`) was the earlier attempt: within noise at 196k in 2026-11 when selection dominated.

SASS (`sm_120f`, per row and 16-key tile): QMMA 16 (= mode 3), SHFL 14 (mode 9: 38), LDS.128 12 + LDS 1 (mode 3's FP8
branch: dots STS 16 + LDS 32 + B LDS), FFMA 64 (two keys per lane, predicated by quad), FMUL 32; 63–64 registers at
`__launch_bounds__(512, 2)`, 0 spills, 2 CTAs per SM. Decode precedent: mode 5 −35 to −45 % per launch vs mode 2,
the relay a further −25 %.

**Expected:** scorer −20 to −45 % → −3 to −7 s of the ~15.6 s scorer time per GPU. Unmeasured; the FP8 kernel is
already 2× the BF16 decode scorer's throughput, so the decode gains are an upper reference.

### 2.2 (c)+(d) Selection, ids, tile height — built

`select_index_data` runs 11 dependent launches per tile, 7 of them one-CTA-per-row grids. v2 per tile: memset (radix
front), `prepare_index_fp8`, `score_fp8_rows`, `score_bf16_rows_fallback` (returns at once unless a row's query does
not round-trip through E4M3), `ib_hist`, `ib_rcollect`, `ib_rfinish` = **7 launches**, and none per row. No ids array
(the causal ids of a dense row are computed in place: `IbKeysT<Causal>`), no full-width 64-bit rank or sort buffers
(the radix keeps 8 B × min(width, 32,768) of boundary keys per row). Workspace per row: 4 B per key + ~290 KB, so at
the same 48 MiB (`WW_PROMPT_INDEX_V2_MIB`) a tile holds:

| max_len (keys) | rows today | rows v2 | tiles / layer today → v2 |
|---:|---:|---:|---:|
| 32,256 (52k) | 65 | 122 | 190 → 101 |
| 115,200 (218k) | 18 | 67 | 683 → 184 |
| 196,608 (381k) | 10 | 46 | 1,229 → 268 |

**Expected:** per v2 tile ~35–50 µs outside the scorer (radix at decode: `ib_rcollect` 15–23 µs, `ib_rfinish`
10.3 µs per C6 group of ~48 rows × 202k) vs 57 µs per today's 4× smaller tile: 58 → ~12 ms per chunk per GPU at 218k,
105 → ~20 at 381k, 16 → ~5 at 52k. Over the prime **−8 to −10 s of GPU time per GPU** (the non-score part falls by
~80 %).

### 2.3 (b) Both GPUs — already in production

`WW_TP2_INDEX=1` (`device_select`, `src/attention.rs:2426`): for prompt chunks (`rt.target_prefill`, layers < 20,
≥ 128 rows, ≥ 16,384 keys) the owner opens a `peer_index::Scan` (the peer mirrors the key history incrementally,
`native/attention_peer_index.cuh`) and every odd tile runs `select_index_data` on the peer, writing its picks straight
into the owner's buffer. The capture shows it: GPU 0 85.1 ms and GPU 1 88.2 ms of scorer per chunk, the same tile
counts. The 243 ms at 381k is **per GPU, already split**; "243 → ~120 with two GPUs" does not apply. What is left on
that axis is balance (the peer also stages q/w, 8 ms per chunk at 218k: v2's 3.7× fewer tiles do not shrink the bytes)
and `WW_CP_INDEX` (key-range split + merge), which is decode-only (`eligible` requires `!target_prefill`), uses mode 2
(BF16) scores and would only replace a row split that already balances. CP-index merge check (asked in the brief):
`ds4_cp_index_merge` concatenates the two sides' top-512 rank keys (global ids), keeps the best 512 with one
`select_tile<4>` and writes them with `cp_chronological` (ascending ids). Exact: the keys are unique (id in the low
word), every global winner is in its own side's top 512, and the output order is the chronological sort, independent
of the merge order. v2 tiles go through the same peer path unchanged (the mode travels with the tile;
`ds4_index_peer_tile` → `select_index_data` → `prompt_index_v2`).

### 2.4 Total

Indexer GPU time per GPU over the prime: ~26 s → ~10–14 s expected. The indexer blocks run on both GPUs with nothing
else in parallel (the `IIII` blocks of the r78 strip), so the wall gain is close to the GPU gain: **expected −8 to
−14 s on the cold prime** (the r78 report's lever 4 said −5 to −8 s for a 20–30 % faster indexer). Per chunk at
position p: ~0.22 ms per 1k positions from the selection and 0.08–0.18 from the scorer, i.e. 60–80 ms at the prime's
mean 202k (× 204 chunks = 12–16 s of GPU time per GPU). Single-prompt TTFT: 505k −3 to −4 s (41 chunks, mean 252k),
196k ~−0.5 s, 60k ~−0.1 s.

## 3. Design

### 3.1 Dispatch (`src/attention.rs`, `src/attention_prompt_index.rs`)

- `index_tiles` → `plan_index_tiles(layer, pos, n, ratio, max_len, score_mode, v2)`. With `v2 = None` (flag unset, or
  decode) it is today's planner line for line. With a v2 config, a tile that is not candidate-filtered, not layer 20,
  and whose mode would be **3** gets `rows = prompt_index::rows(max_len, budget)` (the most rows whose workspace fits
  the budget at `max_len` keys; `tile_bytes` mirrors the native layout byte for byte) and score mode 8 (9 for
  `WW_PROMPT_INDEX_V2=2`). Its width stays `(pos + t + rows) / ratio`, the visible count of its last row.
- Everything downstream is unchanged: `device_select` sizes the workspace with `ds4_attn_scan_bytes(width, rows, 8, 0)`
  (now the v2 layout), alternates tiles with the peer, and calls `ds4_attn_index_select` /
  `ds4_index_peer_tile` with the mode; `select_index_data` branches to `prompt_index_v2` for modes 8 and 9.
- Not v2: layer 20 (candidate blocks), filtered tiles (candidate positions), decode (incl. `WW_INDEX_SELECT_BATCH`,
  `WW_CP_INDEX`), host scoring (`WW_GPU_INDEX=0`), and base modes other than 3 (`WW_PREFILL_BATCHED_MQA=1`,
  BF16 / scalar prompt scorers).

### 3.2 Native (`native/attention_prompt_index.cuh`, included after `attention_index_batch.cuh`)

Per tile, all on the device's legacy stream: `cudaMemsetAsync` (histograms + counters) → `prepare_index_fp8<<<rows>>>`
(unchanged) → `score_fp8_rows<Permuted>` (grid as `multirow_shape`: ≤ 8 rows per CTA, `pv2_shape`) →
`score_bf16_rows_fallback<<<(≤16, rows)>>>` → `ib_hist<false, true>` / `ib_rcollect<false, true>` /
`ib_rfinish<false, true>` with a one-job `IbTable` (`ids = nullptr`, `pos`, `ratio`). Workspace: front (rows × 4,096
histogram words + rows × 4 counters), scores (rows × width), radix lists (rows × (512 + min(width, 32,768)) 64-bit),
packed queries (rows × 4,228 B). The `Causal` template parameter on `IbKeysT` / `IbRadix` / `ib_hist` / `ib_rcollect`
/ `ib_rfinish` defaults to false; the existing instantiations are byte-identical SASS (§6).

## 4. Exactness

**Claim:** for every dense prompt tile, v2 writes the same picks (512 ints per row, same order) as today's mode-3 path
with either selection (`WW_PREFILL_SAMPLED_TOPK` 0 or 1), and, for every tile at least 265 keys wide, the same score
bits at every slot (masked slots −inf).

1. **Scores per (row, key)** against `score_mma_keys<true>` (mode 3):
   - Queries: the same `prepare_index_fp8` writes the same packed E4M3 words, scales and round-trip flag per row.
   - A: the same raw words `low[k*8]`, `high[k*8]`, `low[k*8+4]`, `high[k*8+4]` of the same 132-byte records (key `slot`
     for every slot < width; mode 3 loads key 0 for masked slots, whose result it discards; v2 discards it too).
   - B: in place (mode 9) the same words in the same columns; permuted (mode 8) column n of group g carries head
     8 (n / 2) + 2 g + n % 2 instead of 8 g + n (mode 6's permutation), read from the same packed words.
   - The same m16n8k32 chain per head group, k = 0..3 in order from zero. MMA output elements are independent per
     (key, head); mode 8 additionally assumes that an element does not depend on which column it occupies (mode 6's
     assumption, verified bit for bit for BF16 m16n8k16 on these GPUs; for E4M3 m16n8k32 it is what the GPU test
     checks, mode 9 needs no such assumption).
   - Epilogue: `c × query_scale[h]` (fmul), `× key_scale` (fmul), `fmaxf(0, ·)`, then `fmaf(x_h, w_h, s)` over h = 0..31
     in order from s = 0 with `w_h = bf16(bf16(weight) / 64)`: mode 3's sequence. The relay moves s between lanes by
     shuffles (bits). No add follows a multiply outside the explicit `fmaf`, so FMA contraction cannot differ.
   - Mask: mode 3 writes −inf for `ids < 0`, `index_ids`' rule `k ≥ (pos + row + 1) / ratio` for dense rows; v2 writes
     −inf for the same slots.
   - Rows whose query does not round-trip: mode 3 takes its BF16 branch; `score_bf16_rows_fallback` is that branch's
     code with the causal id computed instead of loaded, in a strided key loop (per-warp work unchanged per key tile).
   - Exception (picks unaffected): today's `select_index_data` stages the packed queries in the rank buffer and falls
     back to BF16 when `width × 16 < 4,228` B (tiles < 265 keys, e.g. the first tile of a prompt's first chunk); v2
     always has room and stays FP8. Such rows see < 512 keys, so both paths select every visible key (step 3).
2. **Selection:** a row's rank key is `index_order(score, id)` for visible slots and 0 for masked ones
   (`PositionRanks`); v2's `IbKeysT<true>` computes exactly that from the score and the causal rule. Nonzero keys are
   unique (the id is the low word) and every exact top-512 selection yields the same set up to masked zeros;
   `chronological_ids` and `ib_rfinish` both write the set's ids ascending with −1 for the masked remainder. The radix
   select's exactness proof and CPU model are in [index-select-batch-2026-12-07.md](index-select-batch-2026-12-07.md)
   §3.3 (deployed since r75; GPU identity tests passed there against the sampled and the sort paths).
3. **Tiling:** a row's scores and picks depend only on its absolute position, the keys, its query and its weights. A
   taller tile has a larger width (the last row's visible count), i.e. a longer masked tail for its earlier rows: more
   −inf slots and more zero ranks, never another visible key. Rows with < 512 visible keys select all of them (radix:
   `selected = min(width, 512)` and the −1 prefill; sampled: zeros sort last).
4. **Owner / peer:** the peer runs the same `select_index_data` on bit copies (keys mirror via `cudaMemcpyPeerAsync`, q
   and w via `stage_index_inputs`); a row's picks are computed entirely on one GPU, so there is no merge. The prefix
   namespace is unchanged (scores and picks identical; `WW_PREFILL_SAMPLED_TOPK` set the precedent).

## 5. Tests

CPU (`cargo test --release --locked --features recipe-prefill,flashinfer-prefill`): **387 passed, 0 failed, 101
ignored** (+ `hop_fusion_stage0` 10 passed); `env -u SHELLOPTS bash tests/run_moe_pressure.sh <libds4.a>` passed;
`tools/check_prompt_selection.cu` still compiles. New (`src/attention_prompt_index.rs`):

- `flag_values` — `1` → mode 8, `2` → mode 9, anything else off; budget default 48 MiB, clamped to 8–128.
- `tile_bytes_match_native` — Rust sizing = `ds4_attn_scan_bytes(…, 8, 0)` = `ds4_attn_prompt_index_v2_layout` for
  13 widths × 8 row counts; candidate blocks and empty shapes rejected.
- `rows_fill_the_budget` — the budget holds and one more row would not; ≥ 3.5× today's rows from 64k keys up.
- `plan_switches_only_dense_tiles` — layers 2/8/14/20/24/36 × 6 positions × 5 spans: rows covered in order, only dense
  non-layer-20 tiles switch, widths are the last row's visible count, filtered tiles and layer 20 identical to today's,
  ≥ 2 tiles and a balanced owner / peer split at the prime's chunks, base modes 0/1/2/4 untouched, `None` = today.

GPU (ignored; **not run**): `cuda_prompt_index_v2_matches`. One chunk per case — pos 0 / 52,224 / 218,112 / 380,928
× 12,288 rows, the last-chunk shapes 393,216 × 10,752 and 403,968 × 32 (ratio 2: layers 2/8/14), and 52,224 × 12,288
at ratio 1 (the dense rows of layers 24–36). Keys: random finite E4M3, scales 2^-12..2^3 (half not powers of two),
every 61st key zero, every 97th a copy of its predecessor (exact score ties). Two plateau cases at 218,112 × 2,048 (added in review): keys in runs of 8,192 identical copies (the 512th key's
boundary bin holds thousands of keys: `ib_rfinish` refines from the global list) and every key identical (all ~110k
visible keys in one bin: past the 32,768-key list, the row rescan); neither radix path had run on a GPU before. Queries: E4M3 × per-head power of two
(the FP8 path), every 16th row arbitrary FP32 (the BF16 fallback), every 41st with a zero head. Signed weights, some
zero. Today's tiles in mode 3 (selection as `WW_PREFILL_SAMPLED_TOPK` is set) vs v2 tiles in modes 8 and 9, on the
owner alone and with odd tiles on the peer (`ds4_index_peer_*`, as `device_select`): all 12,288 × 512 picks compared in
order; scores of the first, middle and last v2 tile compared bit for bit against `ds4_attn_scores` mode 3 with the
causal ids, masked-tail count checked. Filtered tiles and layer 20 are not v2 (the planner test proves they keep
today's tiles), so their GPU path is today's. Run:

```bash
export WW_TEST_DEVICES=0,1    # two inference GPUs visible to the test process; WW_TEST_DEVICE=0 for owner only
for s in 0 1; do
  WW_PREFILL_SAMPLED_TOPK=$s WW_BATCH_TOPK=1 CARGO_TARGET_DIR=/tmp/ds4-prompt-indexer-target \
  cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
    cuda_prompt_index_v2_matches -- --ignored --test-threads=1 --nocapture
done
# Existing end-to-end peer test through device_select (needs the pack), with the flag:
WW_PROMPT_INDEX_V2=1 WW_PREFILL_INDEX_FP8=1 WW_TEST_PACK=... cargo test ... cuda_peer_index_matches_local_tiles -- --ignored
```

If mode 8 fails on scores but mode 9 passes, deploy `WW_PROMPT_INDEX_V2=2` (mode 6's column assumption does not hold
for E4M3 m16n8k32).

## 6. SASS

`nvcc -O3 -arch=sm_120f -Xptxas -v` of `native/attention.cu`: `score_fp8_rows<true>` 63 registers,
`score_fp8_rows<false>` 64 (`__launch_bounds__(512, 2)`; at `(512, 1)` both use 72), `score_bf16_rows_fallback` 48 +
28,800 B static shared, `ib_*<false, true>` like their decode twins; **0 spill stores / loads, 0 stack** for all.
`cuobjdump -sass` of `main` vs this branch: the 85 kernels with unchanged names are identical instruction for
instruction, and the six `ib_*` kernels (renamed by the new template parameter) are identical to their `main` SASS.

## 7. Flags

- `WW_PROMPT_INDEX_V2` (boot-only, default off): `1` mode 8, `2` mode 9. Requires `WW_GPU_INDEX=1` and
  `WW_PREFILL_INDEX_FP8=1` (mode 3 is what it replaces); ignored otherwise.
- `WW_PROMPT_INDEX_V2_MIB` (default 48, 8–128): workspace per v2 tile (owner `rt.buffer`; on the peer it shares the
  256 MiB peer-index limit with the key mirror: 66 MB at 1M positions).
- Both in `gen_override.py` EXTRA (bare keys); `override.yml` regenerated. `nsys_prefill.py` / `nsys_families.py` /
  `nsys_path_families.py` count `score_fp8_rows` and `score_bf16_rows_fallback` as indexer (and `nsys_prefill.py` now
  also `select_tile`, `materialize_rescue_ranks`, `index_ids`, `prepare_index_fp8`).

## 8. REVIEW-CHECKLIST

- [ ] `score_fp8_rows` B fill: target word (g, s, slot, el) ← `packed.q[h / 8][2 s + el / 2][el % 2][(h % 8) * 4 + tq]`
      with h = 8 g + n (in place) / 8 (n / 2) + 2 g + n % 2 (permuted); m16n8k32 B: b0 = k rows 4 tq..4 tq + 3 of
      column n, b1 = +16 (`prepare_index_fp8` layout).
- [ ] Lane head order: c[k / 2][k % 2] (key `pair`) / c[k / 2][2 + k % 2] (key `pair + 8`) is head `head(k)`; the query
      scale and weight are read for that head.
- [ ] Epilogue op order = mode 3 (`c *= qscale` before `* key_scale`), relay chain from 0.f in head order, quad 3
      commits; −inf for slot ≥ visible, nothing for slot ≥ width.
- [ ] `score_bf16_rows_fallback` = mode 3's BF16 branch line for line (q fill, `index_key_pair`, `fast_mma` k = 0..7,
      transpose stride 20, `fmaf(fmaxf(0, dot × scale), weight, score)`), `break` replaces `return` inside the strided
      loop, no `__syncthreads` in the loop.
- [ ] `IbKeysT<true>`: `i < visible ? index_order(scores[i], i) : 0`, visible = `(e.pos + row + 1) / e.ratio` = the
      `index_ids` rule with `pos` = the tile's first position.
- [ ] Workspace: front zeroed every tile before `ib_hist`; `sel` = rows × (512 + min(width, 32,768)) matches
      `IbRadix::sure` / `bnd`; `tile_bytes` = native (CPU test).
- [ ] Planner: v2 only when the base mode is 3, not filtered, not layer 20; rows from `max_len` (≥ every tile width).
- [ ] Peer: stage = workspace + rows × q/w, + mirror ≤ 256 MiB at the default 48 MiB up to ~1.4M positions.
- [ ] Prefix namespace unchanged (intended: identical outputs). If the reviewer prefers the batched-MQA precedent,
      add a namespace string; it only invalidates stored snapshots on deploy.
- [ ] Launch bounds `(512, 2)`: 63–64 registers, 0 spills; `(512, 1)` is the fallback if the A/B shows a loss.

## 9. A/B plan (2-sample cap, ±8 % noise band quoted per arm)

r78 / r80 protocol: one session at 600 W, fresh prefix tier per arm, core dumps and the hang watchdog on, image from
this branch (flags unset = production). Arms: **C** = production env; **X** = production + `WW_PROMPT_INDEX_V2=1`.

0. Identity: `cuda_prompt_index_v2_matches` with `WW_PREFILL_SAMPLED_TOPK=0` and `1` on both GPUs (above); the pack
   test `cuda_peer_index_matches_local_tiles_and_handles_changed_history` with the flag. Stop on any difference; if
   only mode 8 fails, use `=2` for X.
1. **Cold six-client 404k prime, C / X / C** (`six_streams.py --seed 26611502719397 --input 404000 --output 128`,
   `WW_PREFILL_TIMING=1` in every arm): gate **wall −5 s or better** against both controls; per-chunk `attention` host
   ms by position (`prefill_timing.py`: expected 0–64k −10, 192–256k −50 to −80, 320–384k −90 to −150 ms); prime hashes
   6/6 identical to C; 100k needle hash identical (`needle_hash.py`, r68c 2/2).
2. Light nsys on X at +100 s (`nsys-light.yml`, `WW_NVTX=1`): `nsys_prefill.py` indexer family per GPU (218k gate
   ≤ 100 ms vs 141 / 152), `score_fp8_rows` µs per launch and TFLOP/s, tile count 184 per layer (92 per GPU).
3. Single prompt cold TTFT 60k / 196k / 505k (two each, fresh seeds): X ≤ C (expected 505k −3 to −4 s, the others
   inside noise).
4. Decode phases unaffected: C1 404k step, C6 waves, 25k — inside the controls (v2 is prompt-only; the decode index
   kernels' SASS is unchanged).
5. Xid count unchanged (519 at r80), no core / `FAULT-*` / `HANG-*` / fatal line; VRAM peak during the prime within
   +64 MiB of C (same workspace budget).
6. Optional: `WW_PROMPT_INDEX_V2_MIB=96` (more rows, fewer tiles; peer limit still holds up to 404k) as X2 if X wins.

## 10. Doubts

- **Nothing was run on a GPU.** Scores, picks and speed are argued, not measured. The radix select was proven on
  decode groups (≤ 64 jobs, ~10 rows each); here one job has 46–122 rows of 29–196k keys, within its tested limits
  (rows ≤ 65,535, positions ≤ 2^31) but not at these shapes.
- The radix boundary list is sized for the worst case (8 B × min(width, 32,768) per row); at 52k it dominates the
  workspace and limits the tile gain to 1.9×. Rows whose boundary bin exceeds 32,768 keys rescan the row in
  `ib_rfinish` (correct, slow); prompt score distributions might hit that more often than decode's.
- The scorer gain is the least certain number: mode 3 is already FP8 and 194 TFLOP/s; if it is L2-bandwidth-bound
  rather than issue-bound, sharing A across 8 rows helps (8× fewer key reads) but the relay matters less.
- The peer's `stage_index_inputs` (8 ms per chunk at 218k, P2P-bound) does not shrink with fewer tiles.
- Layer 20 and the filtered layers keep today's path; they run only in the 247 non-skipping chunks (+45–100 ms each).
  A v2 for layer 20 would add `ib_*<true>` blocks on the causal keys (`IbKeysT<true>` + the block rule).
