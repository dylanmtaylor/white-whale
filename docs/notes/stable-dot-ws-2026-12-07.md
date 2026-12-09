<!-- status: promoted
conclusion: Weight-stationary `stable_dot` and register-state `route_topk` (`WW_STABLE_DOT_WS`); live since r77.
link: ../../benchmarks/reports/r77-warm-kernels-20261207.md
-->
# Weight-stationary `stable_dot` and register-state `route_topk` (2026-12-07)

Kernel-roofline item #6 ([kernel-roofline-r73 §2 rank 6, §4.4](kernel-roofline-r73-2026-12-07.md)). CPU-only work: no GPU, container or harness was touched. Branch `experiment/stable-dot-ws` from `main` (`6f26940`, production r73) with `docs/kernel-roofline-r73` merged.

Two default-off flags, both bit-exact by construction:

| Flag | What | Default path |
|---|---|---|
| `WW_STABLE_DOT_WS=1` | Mode 5/6 projections (`ds_project`, `native/dense.cu:844`) run a weight-stationary overload `stable_dot(WeightStationary, ...)` (`native/mxfp8.cuh:203`), then the same `mx_sum` | `stable_dot<W, false, 4>` + `mx_sum`: SASS byte-identical to `main` |
| `WW_ROUTE_TOPK_V2=1` | `route_topk_kernel(RegisterState, ...)` (`native/moe.cu:1475`): top-6 state in registers, logits and biases loaded up front | `route_topk_kernel<384, 6>`: SASS byte-identical to `main` |

Both new kernels are **overloads with the same name** as the kernels they replace. The nsys short name stays `stable_dot` / `route_topk_kernel`, so `nsys_path_families.py`, `nsys_idle_ledger.py` (which keys step ownership on `route_topk_kernel`) and every family table compare across arms without tooling changes. ncu and `cuobjdump` tell them apart by the mangled name (`...16WeightStationary...`, `...13RegisterState...`).

## 1. Shapes (verified against the pack)

The roofline listed the router as "FP32 384 × 5,120, 7.86 MB". The pack's safetensors headers say otherwise, and `Runtime::matrix` (`src/runtime.rs:2829`) maps `F32 → mode 5`, `BF16 → mode 6`:

| Matrix | dtype | Shape | Mode | Weight bytes | Splits (`ceil(cols/1024)`) |
|---|---|---|---|---:|---:|
| `layers.N.ffn.gate.weight` (router) | **BF16** | 384 × 5,120 | 6 | **3.93 MB** | 5 |
| `layers.N.hc_attn_fn`, `hc_ffn_fn` (HC projection) | FP32 | 24 × 20,480 | 5 | 1.97 MB | 20 |
| `attn.compressor.wkv` / `wgate` | BF16 | 512 × 5,120 | 6 | 5.24 MB | 5 |
| `attn.indexer.weights_proj` | BF16 | 32 × 5,120 | 6 | 0.33 MB | 5 |
| `attn.indexer.wk` | BF16 | 128 × 512 | 6 | 0.13 MB | 1 |
| `mtp.0.ffn.gate.weight` (drafter router) | BF16 | 128 × 5,120 | 6 | 1.31 MB | 5 |

So the router reads 3.93 MB of BF16 weight, not 7.86 MB of FP32. The activation traffic (FP32 `x`) is as the roofline said. All callers pass `groups = 1`.

## 2. Today's reduction order (`stable_dot<W, Fused = false, T = 4>`)

Launch (`native/dense.cu:833–884`): `grid = (rows, ceil(batch/4), splits)`, 128 threads, then `mx_sum` (`native/mxfp8.cuh:123`). Production sets neither `WW_DOT_TILE` nor `WW_FUSED_GEMV`.

For output `y[token][row]`, with split `z` covering columns `[start, end) = [1024 z, min(1024 z + 1024, cols))`:

1. **Per thread** (`native/mxfp8.cuh:142–151`). Thread `tid` (0..127) starts from `acc = 0.0f`. For `j = start + tid, start + tid + 128, … < end` (at most 8 steps, i = 0..7 in order):
   - `w = float(W[row][j])`;
   - `a = x[token][j]`, rounded to BF16 and back when `W` is BF16 (`:149`);
   - `acc = fmaf(a, w, acc)` (`:150`).
2. **Warp tree** (`:156`). `acc += __shfl_down_sync(acc, d)` for `d = 16, 8, 4, 2, 1`. Lane 0 of warp `w` holds `q_w`.
3. **Warp combine** (`:161`). `P_z = (q_0 + q_1) + (q_2 + q_3)`, stored at `parts[(z · batch + token) · rows + row]`.
4. **Split sum** (`mx_sum`, `:127`). `v = 0; v += P_0; v += P_1; … P_{splits−1}`, then BF16 rounding if `round_output`.

The arithmetic for one output depends only on (row, token, z, tid, i). It does not depend on `T`, the CTA's other tokens, or the grid. The comment at `:132` says so ("splits and FP32 reduction order depend only on K"). That is why a different grouping can be exact.

**Where the time goes.** Every CTA re-reads `T × 1024` activations for a single weight row. Per (row, token, split), each of the 4 warps issues `(8 + 8T) / T = 10` LDG, of which 8 are for x: **40 warp-LDG per (row, token, split), 32 of them activations**.

## 3. The new mapping (`stable_dot(WeightStationary, …)<W, R, TB = 8>`)

Launch (`native/dense.cu:844–859`): `grid = (rows / R, splits, ceil(batch / 8))`, 128 threads, then the same `mx_sum` into the same `parts` layout. **R** (`stable_dot_ws_rows`, `:771`):
- 16 if `batch > 16` and `rows / groups` is a multiple of 16;
- else 8 if it is a multiple of 8;
- else 0, which falls back to today's kernel. Every model matrix is eligible.

CTA `(bx, z, bz)` owns rows `row0 .. row0 + R − 1` (`row0 = R · bx`), split `z` and tokens `8 bz .. 8 bz + count − 1`:
1. **Weights to registers** (`native/mxfp8.cuh:216–220`). Thread `tid` loads `w[r][i] = float(W[row0 + r][start + tid + 128 i])` for r < R and i < 8. These are exactly the columns `stable_dot`'s thread `tid` visits, and the weights are read once per CTA.
2. **Per token `t`**, a CTA-uniform loop (`:223`):
   - load `a[i] = x[token][start + tid + 128 i]` once (BF16-rounded for BF16 W);
   - for each r: `acc[r] = 0`, then `acc[r] = fmaf(a[i], w[r][i], acc[r])` for i = 0..7 with `start + tid + 128 i < end` (`:238`);
   - the shfl-down tree d = 16, 8, 4, 2, 1 on each `acc[r]` (`:243`);
   - lane 0 stores `partial[t][r][warp]` (`:246`).
3. **Combine** (`:252`). After `__syncthreads`, `(p[0] + p[1]) + (p[2] + p[3])` goes to the same `parts` address.

Each token's activations are read once per R rows instead of once per row. Each weight is read once per 8 tokens instead of once per 4.

## 4. Proof of the identical arithmetic sequence

Fix an output (row, token) and split z. The baseline value is `P_z = (q_0 + q_1) + (q_2 + q_3)`, with `q_w = tree(s_{32w}, …, s_{32w+31})` and `s_tid = fmaf(a_{i_n}, w_{i_n}, … fmaf(a_{i_0}, w_{i_0}, 0))` over the i with `j_i = start + tid + 128 i < end`, in increasing i.

1. **Same operands.**
   - `w[r][i]` holds `float(W[row][j_i])`: the same conversion of the same element (the conversion is exact).
   - `a[i]` is the same FP32 load with the same `__float2bfloat16_rn` → `__bfloat162float` round trip under the same `sizeof(W) == 2` condition.
   - Lanes that would read past `end` hold 0. Their guarded `fmaf` steps do not contribute: the compiler may evaluate them and then discard the result with a select (`FSEL`), so an out-of-range thread still ends with the baseline's value (`+0.0f` when it has no in-range step).
2. **Same per-thread chain.** The baseline loop visits `j_0 < j_1 < …` and stops at the first `j ≥ end`. Since `j_i` grows with i, the visited set is a prefix of i = 0..7. The new loop runs i = 0..7 with the guard `j_i < end`: the same prefix, in the same order, starting from `+0.0f`. `fmaf` is a single correctly rounded operation, so equal inputs give equal bits. That includes NaN, ±inf and signed zeros, on the same SM ISA.
3. **Same tree.** Both kernels run with 128 threads and lane = tid mod 32, so lane l of warp w holds `s_{32w+l}` for this (row, token) in both. The tree is the same `__shfl_down_sync` with the same d sequence on that accumulator. Interleaving the R independent accumulators changes no value. The token loop is uniform across the CTA (`count` is per CTA), so all 32 lanes shuffle the same (r, t) together.
4. **Same combine and split sum.**
   - `(p0 + p1) + (p2 + p3)` reads the same four warp values in the same association.
   - `parts` gets the same address.
   - `mx_sum` is unchanged.
   - With `WW_FUSED_GEMV=1` the baseline sums the splits in the last CTA in the same `v = 0; v += P_k` order (`native/mxfp8.cuh:181`). The WS path uses `mx_sum` in either case, so the bits match there too.
5. **No reassociation or contraction.**
   - Both kernels are in the same translation unit with the same flags (`-O3`, no `--use_fast_math`, so no FTZ for `dense.cu`).
   - The `fmaf` calls are explicit.
   - The only other FP operations are adds whose operands come from shuffles or shared memory, so nothing can be contracted into an FMA.
   - SASS check: `FFMA` count = R × 8 per token loop body; `SHFL.DOWN` offsets 0x10, 0x8, 0x4, 0x2, 0x1 × R (§6).

**Consequence for decode graphs.** A row's output is independent of the launch shape. Padding a step to a graph bucket, or crossing the R = 8 → 16 switch at 17 rows, changes no real row's bits. So `tile_switches()` (`src/decode_graph.rs:149`) needs no new switch.

## 5. L2-traffic model (before → after)

Bytes requested from L2 per launch: activations `x` (FP32) plus weights. C6 = 37 rows (`g384×10×5` in the r73 capture), C1 = 8 rows.

| Matrix | Phase | Before: x + W = total | After: x + W = total | Ratio |
|---|---|---|---|---:|
| Router 384 × 5,120 BF16 | C6 (R = 16) | 291.0 + 39.3 = **330.3 MB** | 18.2 + 19.7 = **37.9 MB** | 8.7× |
| Router | C1 (R = 8) | 62.9 + 7.9 = 70.8 MB | 7.9 + 3.9 = 11.8 MB | 6.0× |
| HC 24 × 20,480 FP32 | C6 (R = 8) | 72.7 + 19.7 = 92.4 MB | 9.1 + 9.8 = 18.9 MB | 4.9× |
| HC | C1 (R = 8) | 15.7 + 3.9 = 19.7 MB | 2.0 + 2.0 = 3.9 MB | 5.0× |

**How the table is computed.**
- Before: x = rows × batch × cols × 4 B; W = weight × ceil(batch / 4).
- After: x = (rows / R) × batch × cols × 4 B; W = weight × ceil(batch / 8).

**Expected time.** At the baseline's effective ~8.9 TB/s (330 MB in 36.9 µs), the router's C6 traffic alone would take ~4.3 µs. The shuffle work is unchanged (same count of trees), and the 600 CTAs need ~1.1 waves at 3 CTAs per SM (564 resident). **Expected 6–10 µs** for the router at C6 against 36.9, and HC ~4–6 µs against 14–16. At C1 the router has 240 CTAs and 8 serial tokens per CTA: expected ~6–8 µs against 13.7, latency-bound (see doubt 1).

## 6. SASS (`cuobjdump -sass`, sm_120f, `nvcc -O3`, the build's flags)

`stable_dot`:

| Kernel | REG | Local (stack) | Shared | Static instrs | LDG | SHFL | FFMA | F2F |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline `<bf16, false, 4>` (router) | 40 | 0 | 1,088 | 384 | 15 | 20 | 12 | 12 |
| baseline `<float, false, 4>` (HC) | 40 | 0 | 1,088 | 360 | 15 | 20 | 12 | 0 |
| WS `<bf16, 8, 8>` | 95 | 0 | 2,048 | 744 | 72 | 40 | 64 | 8 |
| WS `<float, 8, 8>` | 93 | 0 | 2,048 | 656 | 72 | 40 | 64 | 0 |
| WS `<bf16, 16, 8>` | 168 | 0 | 3,072 | 1,136 | 136 | 80 | 128 | 8 |
| WS `<float, 16, 8>` | 168 | 0 | 3,072 | 984 | 136 | 80 | 128 | 0 |

- Shared memory includes the 1 KB per-CTA system reservation.
- 168 registers × 128 threads still allows 3 CTAs per SM.
- **Spills: 0 in every variant.**
- The WS static LDG count is R × 8 weights + 8 activations: the weight loads at the top, then one 8-load activation block in the token loop.

**Global loads per output element (dynamic, warp-level LDG per (row, token, split); × splits for a full output):**

| | Baseline T = 4 | WS R = 16, TB = 8 | WS R = 8, TB = 8 |
|---|---:|---:|---:|
| per (row, token, split) | 40 (8 W + 32 x) | 6 (4 W + 2 x) | 8 (4 W + 4 x) |
| router output (5 splits) | 200 | 30 | 40 |
| HC output (20 splits) | 800 | — | 160 |

Partial token tiles (e.g. the last 5 of 37 tokens) raise the W share for those CTAs.

`route_topk_kernel<384, 6>`:

| Kernel | REG | Stack (local) | Static instrs | LDL | STL | LDG | SHFL | LDG placement |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| baseline | 40 | **72 B** | 2,184 | **186** (144 + 42 × .64) | **253** (191 + 62 × .64) | 24 | 90 | interleaved with the insertion: instructions 17, 85, 88, 165, …, 1,294 |
| `RegisterState` | 42 | **0** | 1,800 | **0** | **0** | 24 | 90 | all 24 at instructions 17–43 |

## 7. `route_topk`: did it spill, and what changed

**Yes.** `ptxas` reports a 72-byte stack frame with "0 bytes spill". These are not register spills. `tc[6]`, `ts[6]` and `te[6]` live in local memory because the baseline's `while (i != 0 && corrected > tc[i − 1])` (`native/moe.cu:1418`) indexes them with a run-time `i`. Every insertion, and every step of the 6-round merge pop, round-trips through L1/local: 186 LDL and 253 STL in SASS.

**The rewrite** (`native/moe.cu:1475–1545`):
- **Up-front loads.** The 12 logits and 12 biases per lane are loaded first (`:1487`).
- **Same scan, static indices.** The insertion is the same downward scan written with static indices (`:1499–1507`). A `moving` flag means "the scan reached slot i". At slot i (from K − 1 down to 1):
  - if `moving && corrected > tc[i − 1]`, shift i − 1 into i;
  - else if `moving`, store the new entry at i;
  - if the scan reaches slot 0, store there.

  `tc[i − 1]` is read before the step that would overwrite it, as in the baseline's loop. So the shifted set, the insertion slot and the handling of equal scores are the same: strictly greater moves up, so equal scores keep the earlier (lower) expert first, and a NaN never inserts. The score formula, the cross-lane `__shfl_xor` merge with its `(oc > c || (oc == c && oe < e))` tie rule, the pop and the weight normalisation are the baseline's lines, unchanged.
- **Result:** 0 local memory, 42 registers.

## 8. Tests

- **`cuda_stable_dot_ws_matches`** (`src/runtime.rs`, ignored, GPU).
  - Upload: random FP32 weights (uploaded as FP32 for mode 5 and BF16 for mode 6) for router 384 × 5,120 (mode 6), HC 24 × 20,480 (mode 5), compressor 512 × 5,120, indexer `weights_proj` 32 × 5,120 and `wk` 128 × 512, drafter router 128 × 5,120, and a 48 × 3,000 FP32 matrix (last split 952 columns).
  - Runs: batches 1, 6, 8, 36, 48 and 128, `round_output` 0 and 1, output pre-filled with 0xff bytes (NaN), so an unwritten output fails the finite check on either kernel.
  - No silent fallback: a test-only launch counter (`ds_stable_dot_ws_launches`, bumped at the WS dispatch) must advance by exactly 1 on every forced-on call and by 0 on every forced-off call.
  - Check: `ds_project` with `ds_stable_dot_ws_force(0)` against `(1)`, every output bit compared.
  - Run with: `WW_TEST_DEVICE=0 cargo test --release --locked --features recipe-prefill,flashinfer-prefill cuda_stable_dot_ws_matches -- --ignored --nocapture` (with `CUDA_VISIBLE_DEVICES` set to one inference GPU).
- **`cuda_route_topk_v2_matches`** (`src/moe.rs`, ignored, GPU).
  - Inputs: four logit regimes: continuous; quantized to 0.25 steps with quantized biases (exact ties within and across lanes); all equal (every expert ties); ±inf and NaN mixed with quantized values.
  - Runs: batches 1, 6, 8, 36, 48, 128 and 1,000.
  - Check: `ds_moe_route_topk_to` with `out` and `remote`, baseline against `RegisterState`, every word compared; `remote == out`; no poison left. A third run uses `remote = null`: `out` must equal the baseline, and the remote buffer must keep its poison.
  - No silent fallback: a launch counter (`ds_route_topk_v2_launches`) must advance by 1 on forced-on calls and by 0 on forced-off calls.
  - Same command with the test name.
- **Not run here (no GPU).** Both are written to fail on the first differing bit.
- **Default path:** SASS of `stable_dot<bf16|float, false, 4>` and `route_topk_kernel<384, 6>` is byte-identical before and after this branch.
- **CPU suite:** `cargo test --release --locked --features recipe-prefill,flashinfer-prefill` passes (282 + 10 tests; the two new GPU tests are listed as ignored). `python3 -m unittest discover -s tests -p 'test_*.py'`: 38 tests OK.
- **Mock harness:** `env -u SHELLOPTS bash tests/run_moe_pressure.sh <libds4.a>` passes (exit 0, all scenarios).

## 9. A/B plan (GPU owner; r73 protocol, 2-sample cap)

1. **Identity tests first** (one inference GPU, no server):
   ```bash
   cd /tmp/ds4-stable-dot
   export CARGO_TARGET_DIR=/tmp/ds4-stable-dot-target CUDA_HOME=/usr/local/cuda \
     WW_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
   B="cargo test --release --locked --features recipe-prefill,flashinfer-prefill"
   WW_TEST_DEVICE=0 $B cuda_stable_dot_ws_matches -- --ignored --nocapture
   WW_TEST_DEVICE=0 $B cuda_route_topk_v2_matches -- --ignored --nocapture
   ```
2. **Image:** `cargo build --release --locked --features recipe-prefill,flashinfer-prefill && docker build -t ds4-flash-rs:tp2-sdws-20261207 .` With the flags unset it runs today's path, so C is production on the candidate image.
3. **Bracket C / X / C2**, one boot each, in this order, at 600 W. Each boot: fresh prefix tier, `WW_STEP_TIMING=1 WW_MOE_STATS=0`, then:
   - prime (cold six-client 404k);
   - C6 404k `tools/long_decode.py --clients 6 --output 768 --rounds 2` (2 waves);
   - C1 404k `--clients 1 --rounds 2` (2 waves);
   - 25k `tools/edit_scaling.py --clients 6 --waves 2 --vary 7`.

   With r73's `session.sh` / `check.py` (copied into a new results directory):
   ```bash
   W=/tmp/ds4-stable-dot; IMG=ds4-flash-rs:tp2-sdws-20261207
   C="WT=$W,WW_IMAGE=$IMG,WW_STEP_TIMING=1"
   env -u SHELLOPTS bash $O/session.sh "C:abx,$C,$K" "X:abx,$C,WW_STABLE_DOT_WS=1,WW_ROUTE_TOPK_V2=1,$K" "C2:abx,$C,$K"
   ```
   `$K` is r73's check-token list. Two samples per measured phase, no more. Quote the ±8 % band for C6 tok/s.
4. **nsys light gate**: one boot of X with `WW_NVTX=1` and `nsys-light.yml` (6 s C6 + 2.5 s C1 capture). Then `nsys_idle_ledger.py --layers --pairs --json` → `nsys_path_families.py` on the JSON. The kernel names are unchanged, so the families are directly comparable with GXB2.

**Gates:**
- **sha256 identity:** `rows[*].sha256` identical in C, X and C2 for prime, C6, C1 and 25k (all tools send `temperature: 0`).
- **nsys** (C6 traced):
  - router + HC `stable_dot` on the path **1.59 → ≤ 0.6 ms**. Specifically: `owner moe_entry | stable_dot` 1.47 → ≤ 0.45, and the `| stable_dot` keys in the HC family ≤ 0.15;
  - `stable_dot` g24×5×5 (router, C6) ≤ 12 µs per launch;
  - `route_topk` ≤ 5 µs per launch (from 11.5 / 10.6);
  - nothing else on the path worse by > 0.2 ms.
- **Speed:**
  - C6 `forward_ms` ≤ min(C, C2) − 0.8;
  - C1 flat or better. The C1 MoE entry is host-paced, so expect ×0.5 of the kernel gain there.
- **Health:** no Xid, core or fatal line; watchdog silent; fills ≤ 1.05×; 25k within the C–C2 band.
- **Promotion:** keep-gains rule. If only one flag gains, promote that one. The nsys families separate them (`stable_dot` vs `route_topk`).

## 10. REVIEW-CHECKLIST (self-audit)

- [x] Default path unchanged: flags off → the `stable_dot<W, F, T>` dispatch, `mx_sum` and `route_topk_kernel<384, 6>` launch exactly as before. SASS of the three default kernels is byte-identical (`diff` of `cuobjdump -sass`).
- [x] `expand_prepare` (`native/residual.cu`) untouched.
- [x] Same `parts` layout and size, so `ds_dense_growth` and the scratch accounting are unchanged. No new buffers, counters or host syncs. Static shared memory only, so the kernels are safe inside decode-graph capture.
- [x] Eligibility: `rows % groups == 0` and `(rows / groups) % R == 0`, else today's kernel. All R rows of a CTA read one input group.
- [x] Every `fmaf`, rounding, shuffle and add per output is the baseline's (§4). The test compares bits on all model shapes plus a non-1024-multiple K.
- [x] `route_topk`: same insertion semantics (§7), same merge/pop/weights code; `remote` is written the same way. Test covers ties, NaN and ±inf.
- [x] No spills or local memory in any new kernel (`cuobjdump -res-usage`: STACK 0, LOCAL 0).
- [x] Flags: `std::getenv` read once, plus `ds_*_force` test hooks (−1 = env). Bare keys in `gen_override.py` EXTRA; `override.yml` regenerated by the script; `docs/engine.md` rows.
- [x] Same kernel names, so the nsys tooling and ledgers work unchanged.
- [x] `git diff --cached | grep -n 'sk-'`: no secrets.
- [ ] GPU identity tests, A/B and nsys gate: pending (GPU owner).

## 11. Doubts

1. **C1 occupancy.** At 8 rows the router has 48 × 5 = 240 CTAs. Each thread loads 64 weights, then runs 8 tokens serially. With ~1.3 CTAs per SM the kernel may be latency-bound near 6–8 µs, not the ~3 µs the bytes suggest. The R and TB choices (R = 8 up to 16 rows, else 16; TB = 8) are a model, not a measurement. A GPU sweep of R ∈ {4, 8, 16} and TB ∈ {4, 8, 16} at 8 and 37 rows is the first thing to do if the gate misses. Any combination stays exact.
2. **Shuffle work is unchanged.** One 5-step tree per (row, token, split, warp), as today. This caps the kernel at roughly 4 µs at C6, from SHFL throughput alone (~1.4 M warp shuffles). Going further needs a shared-memory evaluation of the same 31-add tree per output (exact, but more code). Not done.
3. **Prompt batches** (≤ 128 rows, or all rows when `wide_blas` is off) also take the WS kernel when the flag is on. The outputs are identical, so no prefix namespace change. Prompt speed was not modelled.
4. **`WW_FUSED_GEMV=1` with WS**: the WS path always uses `mx_sum` (same order as the fused last-CTA sum). This is argued, not tested, because the fused flag is a static env read.
5. **Static vs dynamic.** The LDG-per-output figures are derived from the mapping and the static SASS, not from ncu. The roofline's §4.6 ncu session (`lts__t_bytes` vs `dram__bytes_read` on `stable_dot`; local bytes on `route_topk_kernel`) confirms or refutes the model.
6. **The roofline's router weight size was off by 2×** (BF16, not FP32). The headroom estimate (36.9 → ~7 µs) did not depend on it, because the x traffic dominates.
