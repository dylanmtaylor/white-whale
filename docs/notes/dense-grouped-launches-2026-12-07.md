<!-- status: promoted
conclusion: Grouped owner dense launches, C6 head token tiles, WS tile knobs: `WW_HEAD_TOKEN_TILES=8` live, `WW_DENSE_GROUPED` not.
link: ../../benchmarks/reports/r77-warm-kernels-20261207.md
-->
# Grouped owner dense launches, C6 head token tiles, WS tile knobs (2026-12-07)

Plateau items #2, #3 and #7 of the [r75 report](../../benchmarks/reports/r75-kernel-levers-20261207.md) §7. CPU-only work: no GPU, container or harness was touched. Branch `experiment/dense-grouped-launches` from `main` (`3731f84`, production r75).

Three default-off flags, each bit-exact by construction:

| Flag | What | Default path |
|---|---|---|
| `WW_DENSE_GROUPED=1` | Independent decode projections that read one input run as one grouped launch sequence (`ds_project_grouped`): `wq_a` + `wkv`, every span's `indexer.wq_b`, every span's `indexer.weights_proj`, each span's compressor `wkv` + `wgate` | per-projection `ds_project`; dense.cu SASS byte-identical |
| `WW_HEAD_TOKEN_TILES=<1\|2\|4\|8>` | Vocabulary head (`mode` 7): up to that many 8-row token tiles per CTA, so a ≤ 64-row C6 head reads its weight half once per CTA wave | `WW_HEAD_ROW_TILES` rule (1/2/4 for verification, 1 for the drafter) |
| `WW_STABLE_DOT_WS_R=<4\|8\|16>`, `WW_STABLE_DOT_WS_TB=<4\|8\|16>` | Rows and tokens per CTA of the weight-stationary `stable_dot` (`WW_STABLE_DOT_WS=1`) | R automatic (8 / 16), TB 8 |

Nothing was measured: identity tests, bracket and gates are for the GPU owner (§9).

## 1. Per-layer dense launch inventory (decode, production flags)

Production decode takes `forward_group` → `forward_group_tp` (`WW_TP_DENSE=1`, grouped attention, grouped rotations, `WW_QKV_PREP_FUSE=1`). In issue order for one layer; a packed projection is 3 launches (`prepare`, `mx_project`, `mx_sum`), a dot is 2 (`stable_dot`, `mx_sum`). Line numbers are this branch's.

| # | Projection | Input | Kind | Scope | Layers | Call site |
|---|---|---|---|---|---|---|
| 1 | `wq_a` (FP8 1,280 × 5,120) | `x` | packed, local | layer | all 40 | `src/attention.rs:2829–2831` (`grouped_wq_a_wkv` or `project`) |
| – | `q_norm` (in place on `qr`) | `wq_a` out | elementwise | layer | all | `src/attention.rs:2864` |
| 2 | `wq_b` (FP8 32,768 × 1,280, row-split) | normed `qr` | **TP** (`ds_tp_project_split`) | layer | all | `src/attention.rs:2925` |
| 3 | `wkv` (FP8 512 × 5,120) | `x` | packed, local | layer | all | TP `src/attention.rs:3696`, non-TP `:2958` |
| – | `kv_norm` / `qkv_prep` | `wkv` out | elementwise | layer | all | `src/attention.rs:3698–3745` |
| 4 | `compressor.wkv` (BF16 512 × 5,120) | span rows of `x` | dot, local | span | 2, 8, 14, 20 | `src/attention.rs:1584–1610` (`append_source`) |
| 5 | `compressor.wgate` (BF16 512 × 5,120) | span rows of `x` | dot, local | span | 2, 8, 14 (ratio 2) | `src/attention.rs:1617–1630` |
| 6 | `indexer.wk` (BF16 128 × 512) | pooled compressed latent | dot, local | span | 2, 8, 14, 20 | `src/attention.rs:1790` (`append_resident`) |
| 7 | `indexer.wq_b` (FP8 4,096 × 1,280) | span rows of normed `qr` | packed, local | span | 2, 8, 14, 20, 24, 28, 32, 36 when `(pos + rows) / ratio > 512` | `src/attention.rs:1962–1975` (`select`) |
| 8 | `indexer.weights_proj` (BF16 32 × 5,120) | span rows of `x` | dot, local | span | same as 7 | `src/attention.rs:1976–1979` |
| 9 | `wo_a` (grouped, row-split halves) | attention output | **TP** (`tp_grouped_halves`) | layer | all | `src/attention.rs:3993` |
| 10 | `wo_b` (halves) | `wo_a` out | **TP** (`linear_dev_halves`) | layer | all | `src/attention.rs:3994` |

Per span, `apply_span` also copied the span's rows of `x` and `qr` (`rt.slice`, a D2D `cudaMemcpy`) before 4–8 (`src/attention.rs:4398–4416`).

### Dependencies

- `x` is final at layer entry. Nothing in the layer writes it.
- `qr` is written by `wq_a` (#1), then in place by `q_norm`. After that only reads follow (`wq_b`, the TP input landing, the index queries). `qkv_prep` writes `q_home` and `kv`, not `qr`.
- `indexer.wk` (#6) reads the compressor's pooled output (#4, #5 → pooling → `append_resident`): it depends on the compressor.
- The TP projections (#2, #9, #10) split rows across both GPUs with their own wires and hop fusion. They are never grouped.

The model is encoded in `DECODE_LAUNCHES` / `dense_groups` (`src/attention.rs`, test-only). A projection `b` may join the group led by the earlier `a` when both are local, use the same kernel family and scope, read the same tensor, and that tensor's last writer comes before `a`. The CPU test `decode_dense_groups_follow_the_data_dependencies` derives the allowed groups:

| Allowed group (same input, kernel, scope) | Implemented as |
|---|---|
| `wq_a`, `wkv` (`x`, packed, layer) | **G1:** one grouped launch per layer |
| `compressor.wkv`, `compressor.wgate`, `indexer.weights_proj` (`x`, dot, span; also across spans) | **G3:** `weights_proj` of every span in one launch; **G4:** each span's `wkv` + `wgate` in one launch |
| `indexer.wq_b` (normed `qr`, packed, span; across spans) | **G2:** every span's `wq_b` in one launch |
| `indexer.wk` (pooled latent, dot, span) | not grouped (§2) |

Negative controls (`dense_groups_reject_dependent_projections`): a writer of `x` between `wq_a` and `wkv`, `wkv` reading `wq_a`'s output, or a kernel-family change all split the pair. `grouped_call_sites_match_the_analysis` checks in the source that the grouped calls sit where the analysis says the inputs are final.

## 2. What runs grouped, and why only that

| Group | Where | Launches before → after (per layer) | C6 per step | C1 per step |
|---|---|---|---|---|
| G1 `wq_a` + `wkv` | every layer, decode (`!target_prefill`) with window keys | 6 → 3 | −120 | −120 |
| G2 `indexer.wq_b` × spans | 8 indexed layers, ≥ 2 spans that project | 3 × spans → 3, plus spans × `qr` row copies → 0 | −120 launches, −48 copies | — |
| G3 `indexer.weights_proj` × spans | same, needs `WW_STABLE_DOT_WS=1` | 2 × spans → 2, plus spans × `x` row copies → 0 on layers 24–36 | −80 launches, −24 copies | — |
| G4 compressor `wkv` + `wgate` | layers 2, 8, 14 (ratio 2), per span, needs WS | 4 → 2 per span | −36 | −6 |
| **Sum** | | | **−356 launches, −72 D2D copies** | **−126** |

C6 = 6 spans at 404k (all 8 indexed layers project).

**Not grouped:**
- `wq_b`, `wo_a`, `wo_b`: tensor-parallel.
- `indexer.wq_b` with `wq_b`: same input, but `wq_b` is TP.
- `indexer.wk`: it runs inside `append_resident` behind per-span pooling state, and only on rows that complete a pool. Little to gain.
- `weights_proj` with the compressor pair (all read `x`, all dots): the compressor outputs on ratio-2 decode are step-outliving (`pair_decode`, off the per-step arena), while the index outputs are per-step `Indexer`-class buffers. One launch with mixed lifetimes is possible, but G3 and G4 already cover both.
- The shared expert and the drafter: outside the owner attention.

**Where G1 moves work:** `wkv` used to run after the TP `wq_b` launch. It now runs with `wq_a`, before `q_norm`, so the `wq_b` launch (and the peer's half) starts later by `wkv`'s own GPU time (≈ 3–5 µs at C6). The saving is two launches' overhead plus the tail of the smaller grid. The nsys gate decides (§9).

## 3. Implementation

**Native.**
- `native/mxfp8.cuh`: the bodies of `mx_project` and the weight-stationary `stable_dot` moved into `mx_project_tile` / `stable_dot_ws_tile`.
  - Both read their tile coordinates through `TileCoord<Builtin>`. The plain kernels use `TileCoord<true>`, which reads the built-in `blockIdx` / `gridDim` registers at the same points as before. The WS body takes `tid` from its kernel, where `__launch_bounds__(128)` bounds it.
  - `cuobjdump -sass` of `dense.o`: **all 41 pre-existing kernels byte-identical** to `main` (§7).
- `native/dense_grouped.{cuh,cu}`: the job tables (`MxGroup`, `DotGroup`, `SumGroup`, up to 16 jobs, passed as `__grid_constant__`) and the grouped overloads `mx_project(DenseGrouped, …)`, `stable_dot(WeightStationary, DenseGrouped, …)` and `mx_sum(DenseGrouped, …)`.
  - A CTA finds its job (the last `first ≤ blockIdx.x`) and decomposes its local index into its job's (x, y, z), x fastest. It then runs the unchanged body.
  - These kernels are in their own translation unit. Adding them to `dense.cu` changed NVVM's code for 12 untouched kernels there: plain `stable_dot` (FMA-free index arithmetic scheduled differently) and the fused `mx_project` variants. The arithmetic was the same, but the default path's SASS was no longer identical, so they moved out.
- `native/dense.cu` `ds_project_grouped(ctx, x, x_elems, jobs, n, mode, growth)` (`:1095`):
  - `growth` non-null means plan only. It returns −2 (nothing launched) unless 1 ≤ n ≤ 16, `WW_FUSED_GEMV` is off, all jobs have the same `cols`, every job has 1–128 rows inside `x`, and:
    - mode 4: rows a multiple of 64, and the effective token tiles (`batch ≥ 32 ? mx_tiles : 1`, `ds_project`'s rule) are the same for all jobs;
    - modes 5/6: WS on, and the same WS row tile for all jobs.
  - Mode 4: one `prepare` over all of `x` (elementwise, so each job's rows get `ds_project`'s BF16 bytes), then the grouped `mx_project` and the grouped `mx_sum`.
  - Modes 5/6: the grouped WS `stable_dot` (FP32 `x` read directly, as in `ds_project`), then the grouped `mx_sum`.
  - Per job: `splits = mx_splits(rows, cols)` / `ceil(cols / 1024)` (with `full_rows = rows`, as `linear_dev` passes it), its own slice of the partial buffer in its standalone layout, and its own `round` flag. Counter: `ds_dense_grouped_launches`.

**Rust.**
- `Runtime::linear_dev_grouped(x, &[GroupedProjection { name, row, batch }])` (`src/runtime.rs:3093`) returns `Ok(None)` with nothing launched or allocated in these cases: flag off, prompt ingestion, fewer than two jobs, a matrix not uploaded yet (the first step's `linear_dev` uploads it), a TP or full-decode matrix, another device, mixed modes, or a −2 from the plan. Otherwise it reserves the plan's growth, allocates one output per job, launches, and returns the outputs.
- Call sites (`src/attention.rs`):
  - `grouped_wq_a_wkv` (G1), whose raw `kv` replaces the later `wkv` projection in both decode paths;
  - `grouped_index_projections` (G2 + G3), before the span loop of `forward_group` and of `forward_group_tp`. It runs under the `Indexer` arena class, for the spans whose `select` will project (same layer test and `(pos + rows) / ratio > TOP`). Its outputs reach `select` through `apply_span(…, pre_index)`;
  - the compressor pair in `append_source` (G4), under `step_outliving` when `pair_decode`.
- Every fallback is the old call, unchanged.

## 4. Exactness of the grouped launches (item 1)

Fix a job and an output (token τ, row ρ):

1. **Input bytes.** Mode 4: the grouped `prepare` computes `bf16(x[i])` for every i, and `ds_project`'s `prepare` computes the same for its `nx` elements (`quant = false`: batch ≤ 128). The job's input pointer is `values + in_offset`, which addresses the same rows `ds_project` would read at `x + in_offset`. Modes 5/6 read FP32 `x + in_offset`, as `ds_project` does.
2. **Tile body.** The CTA that owns (ρ, τ, split z) gets the same (x, y, z) coordinates as in the job's standalone launch: same `gx`, same `gy` from the same token-tile count, same split count. It runs the same body code with the same weights, scales, rows, cols, batch, groups = 1 and splits.
   - `mx_project_tile`: same A fragments, same B loads, the same `mma.sync` sequence over `[z·kt/splits, (z+1)·kt/splits)`, stored to the same partial index (relative to the job's slice).
   - `stable_dot_ws_tile`: the same `fmaf` chain per thread, the same shuffle tree and the same `(p0+p1)+(p2+p3)`.
3. **Split sum.** The grouped `mx_sum` element i of job k runs `v = 0; v += parts[k'·count + i]` for k' = 0..splits−1, then the job's rounding. That is `mx_sum`'s loop.
4. **No cross-job effect.** Jobs write disjoint partial slices and disjoint outputs. A job reads only its own input rows, weights and partial slice.
5. **Same SASS families.** Grouped vs plain:
   - `mx_project` <1/2/4>: HMMA 5/6/12, LDG 20/18/30, F2F 20/12/12, identical counts.
   - WS `stable_dot`: FFMA, SHFL, LDG, F2F and FSEL identical. FADD is 12 lower in the grouped kernels, and LDS.128 and STG.E are 5 → 1: the plain kernel unrolls the final combine loop (`for o = tid; o < count·R; o += blockDim.x`) into one remainder copy plus a 4× body, the grouped kernel keeps one copy. Every copy, in both kernels, is `LDS.128 {p0,p1,p2,p3}; a = p0+p1; b = p2+p3; a+b; STG` (4 extra copies × 3 FADD = 12). No add is dropped and no association changes: each output is the one `(p0+p1)+(p2+p3)` expression (independent review, `cuobjdump -sass`, all 18 pairs).
   - `mx_sum`: FADD 29, LDG 29, identical.
   - No FFMA appears that is not in the plain kernel, so there is no new contraction.

Because each output's bits do not depend on the launch shape, mixing grouped and per-call steps (the first step uploads, a fallback step) changes nothing.

## 5. Weight-stationary R and TB (item 3)

`WW_STABLE_DOT_WS_R` ∈ {4, 8, 16} (unset = today's automatic choice; a value that does not divide the rows falls back to it) and `WW_STABLE_DOT_WS_TB` ∈ {4, 8, 16} (unset = 8). They are parsed in Rust (`stable_dot_ws_tiles`) and set once per process through `ds_stable_dot_ws_set_tiles`. All 9 pairs × 2 weight types are instantiated, plain and grouped. Per-pair launch counters: `ds_stable_dot_ws_tile_launches(R, TB)`.

**The WS proof** ([stable-dot-ws §4](stable-dot-ws-2026-12-07.md)), re-checked for TB ≠ 8 and R = 4:
- **Per-thread columns** are `j_i = start + tid + 128 i`. They depend on the split and `tid` only (`blockDim = 128` for every pair). R selects which weight rows a CTA holds, `row0 = R · bx`. TB selects which tokens it loops over, `first = TB · bz`.
- **Accumulators.** Each (row r, token t) has its own `acc[r]`, zeroed per token. The chain is `fmaf` over i = 0..7 with the guard `j_i < end`, the same prefix in the same order for any R or TB. With R = 4, four accumulators are interleaved instead of 8 or 16. Interleaving independent chains changes no value.
- **Tree.** `__shfl_down_sync` with d = 16, 8, 4, 2, 1 on each `acc[r]`. The token loop count `min(TB, batch − first)` is uniform per CTA for every TB, so all 32 lanes shuffle together.
- **Combine.**
  - `partial[TB][R][4]`: every (t, r, warp) slot is written once, before the single `__syncthreads`.
  - The combine loop covers `count · R ≤ 256` slots with 128 threads (2 iterations at R = TB = 16).
  - It computes `(p0+p1)+(p2+p3)` for each slot and stores to `parts[(z·batch + first + t)·rows + row0 + r]`. That is the address of the plain kernel for the same output.
- **SASS:**
  - FFMA = 8 R, SHFL = 5 R, LDG = 8 R + 8 for every TB, so TB changes only the loop trip count.
  - R = 4: FFMA 32, SHFL 20, 56–60 registers. R = 8: 93–95 registers. R = 16: 168 registers.
  - 0 stack and 0 local memory for all 36 kernels (§7).
- **Eligibility.** A forced R must divide `rows / groups`. If it does not (HC 24 rows with R = 16), the dispatch falls back to the automatic R. The test asserts the counter of the pair that actually ran.

Doubt 1 of the WS doc (C1 latency at 8 rows: 240 CTAs, ~1.3 per SM) is what R = 4 addresses (480 CTAs, a third of the registers). TB = 4 halves the serial token loop. At C6 (37 rows) R = 16 / TB = 16 minimises L2 traffic. The sweep picks.

## 6. C6 head token tiles (item 2)

**Today:**
- The head (`head.weight` BF16 → `mode` 7, TP halves of 64,640 × 5,120) runs `mx_project<true, T>`. `mx_splits(64,640, 5,120) = 1`, so there is one split.
- `T` = `dense_mx_tiles(mode 7)`:
  - target verification with `WW_HEAD_ROW_TILES=1` (production): 1 / 2 / 4 at ≤ 8 / ≤ 16 / > 16 rows;
  - the drafter (not verification), and anything without the flag: 1.
- The grid is `1,010 × ceil(rows / 8T) × 1`. CTAs launch x fastest, so every token-tile column of CTAs streams the 331 MB FP8 weight (plus 10 MB of scales) through L2 again. L2 is far smaller than the weight.
  - At C6 the drafter head (48 rows, 1 tile, `1010×6`) read 1.22 GB from DRAM in 860 µs. That is 3.6× its 341 MB (r75 ncu; some CTA waves overlap in L2).
  - The target head (4 tiles, `1010×2` above 32 rows) reads its weight about twice.
- `dense_mx_tiles` already returned 4 for every head batch above 16 rows. There was no 32-row threshold for the head (`tiles = (mode == 7 || batch >= 32) ? mx_tiles : 1`).

**Change:**
- `WW_HEAD_TOKEN_TILES=n` makes every mode-7 projection use `head_tiles_for(n, rows)`: the fewest power-of-two tiles that cover the rows, capped at n. With 8, all heads up to 64 rows (C6: 36–48) run one CTA column, `1010 × 1`, and read the weight once.
- Unset keeps today's rule. Set, it overrides `WW_HEAD_ROW_TILES` and also covers the drafter head (verification flag off).
- Native side: `mx_project<true, 8>` and `<true, 8, true>` (fused, `WW_FUSED_GEMV`). `ds_project` now rejects any tile count other than 1, 2, 4, or 8 on mode 7. Before, an unsupported count silently launched a grid the kernel did not cover. Counter: `ds_head_tiles8_launches`.

**Exactness:** tiles partition tokens, not K.
- For token τ the CTA is (x, ⌊τ / 8T⌋, z), the tile is t = (τ mod 8T) / 8, and the MMA column is τ mod 8. That is the same column position as with one tile.
- A fragments: same (x, k-tile, lane).
- B: the input row τ, rounded the same way.
- The accumulator `c[t]` starts at 0 and runs over the same k-tile range `[z·kt/splits, (z+1)·kt/splits)`, because the split count depends on `full_rows` and `cols` only.
- Same partial address, same `mx_sum` (with mode 7 forcing BF16 rounding).
- No reduction order changes, so the setting is exact, as R3-2's 1/2/4-tile tests already showed (`cuda_verification_tiles_are_bit_identical_on_decode_shapes`).
- Register cost: `mx_project<true, 8>` uses 78 registers (4 tiles: 56). 0 stack and 0 local memory.

**Decode graphs:** the tile choice changes with rows but no output bit does, so `tile_switches` needs no new switch (as for `WW_VERIFY_MX_TILES_UPTO`).

**Expected:**
- The C6 drafter head goes from 860 µs toward the ~240 µs DRAM floor (341 MB at 1.4 TB/s) and the target head from ~520 µs toward the same floor. That is ~0.75 ms per C6 step in the roofline estimate.
- Risk: 1,010 CTAs with 8× the MMA work each, about 5.4 waves. If the tail dominates, 4 tiles (`1010 × 2` at 33–64 rows) is the fallback setting.

## 7. SASS (`cuobjdump`, sm_120f, the build's flags, `nvcc -O3`)

- **Default path.** `dense.o` against `main`'s: **41 / 41 kernels byte-identical** (instruction words compared, comments stripped). The kernels are `mx_project<·,·,·>` ×12, `stable_dot<·,·,·>` ×12, WS `<·,8|16,8>` ×4, `head_gemv`, `prepare`, `mx_sum`, `mx_retile` and the prefill kernels.
- **New in `dense.o`:** 14 WS `(R, TB)` instantiations and `mx_project<true, 8, false|true>`.
- **`dense_grouped.o`:** 18 grouped WS kernels, `mx_project<false, 1|2|4>(DenseGrouped)` and the grouped `mx_sum`.

| Kernel | REG | STACK | LOCAL | Shared (incl. 1 KB reserve) |
|---|---:|---:|---:|---:|
| `mx_project<true, 8, false>` (head) | 78 | 0 | 0 | 0 |
| `mx_project<true, 8, true>` (head, fused) | 76 | 0 | 0 | 1,028 |
| WS R = 4, TB 4/8/16 (bf16 / f32) | 56 / 60 | 0 | 0 | 1,280–2,048 |
| WS R = 8, TB 4/16 | 95 / 93 | 0 | 0 | 1,536 / 3,072 |
| WS R = 16, TB 4/16 | 168 | 0 | 0 | 2,048 / 5,120 |
| grouped `mx_project` <1 / 2 / 4> | 40 / 40 / 56 | 0 | 0 | 0 |
| grouped WS R = 4 / 8 / 16 | 58–59 / 94 / 168 | 0 | 0 | as plain |
| grouped `mx_sum` | 40 | 0 | 0 | 0 |

**Spills: 0 in every kernel of both objects** (`cuobjdump -res-usage`: STACK 0, LOCAL 0 for all 57 + 22 functions).

## 8. Tests

**CPU** (`cargo test --release --locked --features recipe-prefill,flashinfer-prefill`): **308 + 10 pass**, 90 + 1 ignored. Python `unittest discover -s tests`: 51 OK. `env -u SHELLOPTS bash tests/run_moe_pressure.sh <libds4.a>`: exit 0. New CPU tests:
- `attention::dense_group_tests::decode_dense_groups_follow_the_data_dependencies`: the dependency table → allowed groups; TP excluded; every implemented group is allowed.
- `dense_groups_reject_dependent_projections`: the negative controls of §1.
- `grouped_call_sites_match_the_analysis`: the grouped calls come after `q_norm` and the `wq_b` launch, and before the span loop.
- `runtime::tests::dense_group_knobs_are_parsed_strictly`: `WW_HEAD_TOKEN_TILES`, `WW_DENSE_GROUPED`, `WW_STABLE_DOT_WS_R` / `_TB`.
- `head_token_tiles_cover_the_rows_up_to_the_limit`: `head_tiles_for` and the `dense_mx_tiles` wiring (unset = today's rule; other modes ignore the knob).
- `dense_job_mirrors_the_native_layout_and_split_rules`: `DenseJob` ↔ `DsDenseJob` layout (48 bytes), and the native split and tile rules.

**GPU (ignored; not run here).** Every check compares bits. Outputs start as NaN bytes. Launch counters prove that the new kernel ran.
- `cuda_dense_grouped_matches`: groups G1–G4 on the model shapes at 1 / 6 / 36 / 48 / 128 rows. The per-span groups split into up to six spans (1×1 … 6×21–22). Checked with `round` 0/1, packed tiles 1, 2 and 4, and every WS (R, TB) plus automatic R, against one `ds_project` per job. For the dots the reference is the plain `stable_dot<W, false, 4>`. `ds_dense_grouped_launches` must advance by 1 per grouped call, and the (R, TB) counter by 1.
- `cuda_head_token_tiles_matches`: the production head half (64,640 × 5,120, 1 split) and a 1,024-row slice (32 splits), rows 1..=128. Tile counts come from `dense_mx_tiles` for today's rule and for `WW_HEAD_TOKEN_TILES` = 2 / 4 / 8, each compared with one tile. The eight-tile counter must advance exactly when 8 tiles were requested.
- `cuda_stable_dot_ws_tiles_match`: the seven mode-5/6 shapes of `cuda_stable_dot_ws_matches` × rows 1 / 6 / 36 / 48 / 128 × round 0/1 × all 10 (R, TB) settings, against the plain `stable_dot`, with the pair's counter asserted.

## 9. A/B plan (GPU owner; r75 protocol, two samples per measured phase)

**1. Identity first** (one inference GPU, no server):
```bash
cd /tmp/ds4-dense-group
export CARGO_TARGET_DIR=/tmp/ds4-dense-group-target CUDA_HOME=/usr/local/cuda \
  WW_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
B="cargo test --release --locked --features recipe-prefill,flashinfer-prefill"
for t in cuda_dense_grouped_matches cuda_head_token_tiles_matches cuda_stable_dot_ws_tiles_match \
         cuda_stable_dot_ws_matches cuda_verification_tiles_are_bit_identical_on_decode_shapes \
         packed_dense_matches_mxfp8_and_is_batch_invariant; do
  WW_TEST_DEVICE=0 $B $t -- --ignored --nocapture --test-threads=1
done
```

**2. Image:**
```bash
cargo build --release --locked --features recipe-prefill,flashinfer-prefill && docker build -t ds4-flash-rs:tp2-dgrp-cand-20261207 .
```
With the flags unset this is production r75.

**3. Bracket C / X1 / X2 / X3 / C**, kind `abx` (prime, C6 404k ×2, C1 404k ×2, 25k ×2), production env + `WW_STEP_TIMING=1 WW_MOE_STATS=0`, fresh prefix tier, 600 W. Use r75's `session.sh` / `check.py` / `arm.sh`, copied into a new results directory `$O`:
```bash
C="WT=/tmp/ds4-dense-group,WW_IMAGE=ds4-flash-rs:tp2-dgrp-cand-20261207,WW_STEP_TIMING=1"
K="CHECK=--off,CHECK=--arena2"
env -u SHELLOPTS bash $O/session.sh \
  "BC1:abx,$C,$K" \
  "BX1:abx,$C,WW_DENSE_GROUPED=1,$K" \
  "BX2:abx,$C,WW_HEAD_TOKEN_TILES=8,$K" \
  "BX3:abx,$C,WW_STABLE_DOT_WS_R=<r>,WW_STABLE_DOT_WS_TB=<tb>,$K" \
  "BC2:abx,$C,$K"
```
- **X3's pair** comes from a sweep first. In one boot, with `WW_NVTX=1` and the light nsys gate, run C1 and C6 and read the per-launch `stable_dot` µs (router `g…×5×…`, HC) for R ∈ {4, 8, 16} × TB ∈ {4, 8, 16}.
  - That is 9 boots of kind `gate` at one wave each. This is a kernel-time screen, not a speed sample, so the 2-sample cap applies to the bracket only.
  - Bracket the best pair. If C1 and C6 prefer different R, use automatic R (0) with the C6 TB.
- **X2 alternative:** if the 8-tile head shows a tail in the gate, add `BX2b: WW_HEAD_TOKEN_TILES=4`.

**4. nsys light gates** (kind `gate`, `WW_NVTX=1`), one boot each of GC, GX1, GX2, GX3. Analyse with r75's `analyze_gate.sh` (`nsys_idle_ledger.py --layers --pairs --json` → `nsys_path_families.py`, plus `nsys_phase_shapes.py` with `mx_project,mx_sum,prepare,stable_dot`), then `cmp_gate.sh`.

**5. ncu one-pass** on the head (r75 `ncu_session.sh`, one C6 wave): `dram__bytes_read.sum` of the head `mx_project`.

**Gates.**

| Arm | Speed | nsys (C6 traced, per step) | Other |
|---|---|---|---|
| X1 `WW_DENSE_GROUPED=1` | C6 `forward_ms` ≤ min(C) − 0.5; C1 flat or better | `attn dense mx_project (+mx_sum/prepare)`: launches per step ≥ 350 fewer (`nsys_phase_shapes.py` counts), family ms ≤ control − 0.5 (4.66 → ≤ 4.2); HC/dot family not worse by > 0.1 (G3/G4 move into it); TP `wq_b` start (owner attn first `hop_*` after `wq_a`) not later by > 10 µs per layer | per-layer `wkv` moved earlier: check the `attn_q` NVTX range |
| X2 `WW_HEAD_TOKEN_TILES=8` | C6 `forward_ms` + `finish_ms` ≤ min(C) − 0.4; C1 flat | `tail: head+drafter mx_project` 1.97 → ≤ 1.4 ms | ncu: head DRAM read per launch ≤ 1.3× the weight (≤ 450 MB, from 1.22 GB) |
| X3 R/TB | C1 step ≤ min(C) − 0.1 or C6 `forward_ms` ≤ min(C) − 0.2 | router `stable_dot` ≤ 12 µs per launch at C6 (r75: 15.4); router + HC on path ≤ 0.9 ms (r75: 1.07) | |

**For every arm:**
- **sha256 identity:** `rows[*].sha256` identical to C in prime, C6, C1 and 25k (`check.py --off --arena2` PASS).
- **Health:** no Xid change, core, fatal line or watchdog trigger; fills ×0.95–1.05; MoE OOM retry lines within the controls' range; VRAM floors inside the controls' range.
- **Promotion:** keep-gains rule. Each flag is independent, so promote any that passes.

## 10. REVIEW-CHECKLIST (self-audit)

- [x] **Default path unchanged.** Flags unset → same Rust calls (grouping returns `None` before allocating anything) and the same native dispatch. `dense.o` SASS of all 41 pre-existing kernels is byte-identical to `main` (the grouped kernels live in their own TU for this reason, §3). The WS default (R automatic, TB 8) takes the same instantiation as before.
- [x] **New validity check on the default path:** `ds_project` returns an error for token-tile counts outside {1, 2, 4} (plus 8 on mode 7). Production passes 1/2/4 only. The old code launched a wrong grid for such values.
- [x] **Data dependencies** encoded and tested (§1). Grouped inputs are final at the grouped launch (`x` at layer entry; `qr` after `q_norm`). Outputs are fresh buffers. No member reads another member's output.
- [x] **Fallbacks are the old calls,** and every eligibility mismatch falls back:
  - mixed modes or tiles, WS off for dots, `WW_FUSED_GEMV`, more than 16 jobs or more than 128 rows;
  - TP, full-decode, not-yet-uploaded or foreign matrices;
  - prompt ingestion.

  The decision is made before any allocation or launch.
- [x] **Scratch:** the plan reports growth (input + Σ partials) and `linear_dev_grouped` reserves it, as `ds_dense_growth` does for `linear_dev`. Same `Context` buffers (`short_input`, `partial`). Their reallocation bumps the scratch epoch as before.
- [x] **Arena classes / lifetimes:** G2 / G3 outputs are allocated under the `Indexer` class (as in `select`). G4 runs under `step_outliving` when `pair_decode` (as before). G1 uses the layer's class. No buffer is read by the peer or a side stream that was not before.
- [x] **Capture-safe:** job tables are kernel parameters. No host sync and no device-side tables.
- [x] **No spills or local memory** in any new or changed kernel (§7).
- [x] **Flags:** parsed strictly in Rust (CPU tests). Bare keys in `gen_override.py` EXTRA. `override.yml` regenerated (153 production / 108 experimental). Rows in `docs/engine.md`.
- [x] **nsys names unchanged** (`mx_project`, `stable_dot`, `mx_sum`, `prepare`), so families and ledgers compare across arms. ncu / cuobjdump tell the kernels apart by mangled name (`…DenseGrouped…`).
- [x] `git diff --cached | grep -n 'sk-'`: no secrets.
- [ ] GPU identity tests, sweep, bracket, nsys and ncu gates: pending (GPU owner).

## 11. Doubts

1. **G1 delays the TP `wq_b` start** by `wkv`'s GPU time (≈ 3–5 µs per layer at C6, ≈ 2 µs at C1). If the peer's `wq_b` half is on the critical path, that can cancel G1's launch savings. Then the fallback is to keep G2 + G3 + G4 and drop G1: `wkv` cannot join a launch after `wq_b`, because the only later projections on `x` are dots. The gate reads the `attn_q` range.
2. **Launch savings ≠ time** unless those launches are on the critical path and launch-bound. The r75 ledger has the owner dense family at 4.66 ms (C6), and the ~1 ms estimate assumed ~3 µs per removed launch. The per-CTA job lookup (≤ 16 compares) and index decomposition add ~150 instructions per CTA. That is negligible against the MMA loop but not zero for `mx_sum`.
3. **The WS grouped kernels unroll the final combine loop differently** (FADD −12 per kernel). Settled in SASS (§4 item 5): 5 vs 1 copies of the same 3-FADD combine body; per-output arithmetic is the same single expression. The GPU test confirms it on data.
4. **The fused 8-tile head kernel** (`WW_FUSED_GEMV=1`) is argued, not tested: the fused flag is a static environment read, as in r75's WS doubt 4. Production does not set it.
5. **`WW_HEAD_TOKEN_TILES=8` reduces the head grid to 1,010 CTAs** with 8× the work each. The DRAM model says ~0.24 ms per head, but a 5.4-wave tail could eat part of it. The 4-tile setting is the fallback arm.
6. **Mixed span sizes across the 16-row WS boundary** (e.g. one 20-row span among 8-row spans) make G3 fall back for that layer: the plan needs one R for all jobs. C6 at speculative width ≤ 9 never hits this.
7. **The decode-graph path (`WW_DECODE_GRAPH=2`, not production):** `graph_head` keeps its per-projection calls (no G1), and `graph_body` passes no pre-computed index projections (no G2/G3). G4 does apply there: `graph_body` → `apply_span` → `append_source` on the compressor layers. The graph body runs eagerly (outside capture), and G4's outputs are bit-identical, so this is exact; it is untested in that mode.
