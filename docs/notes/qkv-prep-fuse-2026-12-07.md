<!-- status: promoted
conclusion: q/kv preparation fusion (`WW_QKV_PREP_FUSE`); live.
link: ../../benchmarks/reports/r75-kernel-levers-20261207.md
-->
# q/kv preparation fusion (`WW_QKV_PREP_FUSE`, 2026-12-07)

Roofline item #7 ([kernel-roofline-r73](kernel-roofline-r73-2026-12-07.md)): q/kv prep is 1.17 ms (C6) / 0.74 ms (C1) of traced kernel time per step. The [R4-6 per-layer budget](r4-6-c1-headsplit-2026-12-06.md) splits the C1 step's 0.70 ms into `normalize_rows` 0.370, `transform_heads` 0.274, `interleave` 0.072 and `window_rows` 0.032. Every one of these kernels runs one block per row (or per row and head), so its time is launch and latency, not bandwidth.

Branch `experiment/qkv-prep-fuse` on `candidate/r75` (1118885). The flag is off by default. CPU-only work: **no GPU numbers yet**.

## 1. The kernel sequence today (grouped decode, production flags)

Production runs `WW_GROUP_ATTN=1 WW_GROUP_ROT=1 WW_GROUP_WIN=1 WW_FAST_ATTN=1 WW_UPLOAD_STREAM=attn,route`, with no `WW_DECODE_TP` and no `WW_DECODE_GRAPH`. That puts every decode layer on `forward_group`'s grouped-rotation route. Line numbers below are `candidate/r75`; `native/attention.cu` kernels are unchanged on the branch.

| # | Launch | Where (r75) | Grid × block | Operates on |
|---|--------|-------------|--------------|-------------|
| — | `wq_a` projection (`project`) | `src/attention.rs:2543` | — | x → `qr` [rows × 1280] |
| 1 | **q norm** `normalize_rows<true>` (`ds4_attn_normalize_to`) | `src/attention.rs:2575` → `native/attention.cu:95` (TP-input `remote` store at :115) | rows × 256 | `qr` in place, plus `remote` when `WW_HOP_FUSION_TP_INPUT=direct` |
| — | `wq_b` projection (TP halves, hop fusion) | `src/attention.rs:2642` | — | `qr` → `q` [rows × 64 × 512] |
| — | `wkv` projection | `src/attention.rs:2650` | — | x → `kv` [rows × 512] |
| 2 | **kv norm** `normalize_rows<true>` (`ds4_attn_normalize`) | `src/attention.rs:2654` → `native/attention.cu:95` | rows × 256 | `kv` in place |
| — | rotary angles `stage_upload` (upload-stream ring slot) | `src/attention.rs:2688` | — | `freqs` [rows × 32 float2] |
| 3 | **q rotation** `transform_heads(q, null, freqs, 64, 512, 0, 0)` | `src/attention.rs:2691` → `native/attention.cu:121` | rows·64 × 128 | `q` in place: BF16-round the row, rotate the last 64 columns |
| 4 | **window packing** `transform_heads(kv, packed, freqs, 1, 512, 64, 0)` | `src/attention.rs:2708` | rows × 128 | `kv` → `packed` BF16: rotate, FP8 QDQ (64-column groups) of the first 448 columns |
| — | per-span `apply_span` (compressor, indexer), grouped index select, `ds4_attn_sparse_fast_group` (attention core) | `:2756`, `:2843` | — | — |
| 5 | **window rows** `window_rows` | `src/attention.rs:2875` → `native/attention.cu:446` | pairs × 64 | `packed` rows → window rings |
| 6 | **output rotation** `transform_heads(o, null, freqs, 64, 512, 32, 1)` | `src/attention.rs:2884` | rows·64 × 128 | `o` in place: inverse rotation + FP8 QDQ (32-column groups) |
| — | `wo_a` projection | `src/attention.rs:2901` | — | — |

That is **6 launches per layer** in this family. The roofline's "~8" also counts `hop_interleave_split` and the compressor, which this branch does not touch. Over 40 layers that makes **240 launches per forward pass**. The count is the same at C1 (6–10 rows) and C6 (36–48 rows), because the grouped path issues one launch per layer whatever the row count. Only the grids grow.

`freqs` is read three times: by launches 3, 4 and 6 (the upload-stream review's three reads).

**What the TP wire carries.** With `WW_HOP_FUSION_TP_INPUT=direct`, `normalize_rows<true>`'s `remote` store writes the **normalized `qr`**: the `wq_b` input, 1280 wide. There is no rotation in it. The q rotation acts on `wq_b`'s output. **So the q norm cannot be fused with the q rotation: a GEMM (`wq_b`, on both GPUs) sits between them.** The kernels that really are adjacent are kv norm → q rotation → window packing (launches 2–4; only the host `stage_upload` sits between them) and window rows → output rotation (launches 5–6, which touch disjoint memory).

The other routes have the same structure:
- `graph_head` / `graph_tail` (`WW_DECODE_GRAPH=2`): `:2969`, `:3199`.
- `forward_group_tp` (`WW_DECODE_TP=1`): `:3287`. Here the owner issues the kv norm, q-home rotation and window packing, the peer issues the q-peer rotation, and each device issues its own window rows + output rotation.

## 2. What `WW_QKV_PREP_FUSE=1` does

The kernels are new, in `native/attention.cu` after `ds4_attn_transform`. `normalize_rows`, `transform_heads` and `window_rows` are untouched, and their SASS is byte-identical to r75 (§5).

| New launch | Replaces | Grid × block |
|------------|----------|--------------|
| `normalize_rows_v2<1280, 256>` (`ds4_attn_normalize_to_v2`) | launch 1 (same `remote` argument, same store point) | rows × 256 |
| `qkv_prep` (`ds4_attn_qkv_prep`) | launches 2 + 3 + 4 | rows·(1 + nheads) × 128: blocks [0, rows) = key rows, then the q head blocks in `transform_heads`' order |
| `window_out_rot` (`ds4_attn_window_out_rot`) | launches 5 + 6 (only when there are window pairs; otherwise launch 6 stays `transform_heads`) | (pairs + rows·nheads) × 128 |

The family drops from **6 to 3 launches per layer, so 240 → 120 per forward pass** (unit test `qkv_prep_dispatch_launches_and_plan`). The same substitution applies on the other routes:
- `graph_head` / `graph_tail` use `normalize_q` + `qkv_prep` and `window_out_rot`;
- `forward_group_tp` puts `qkv_prep` on the owner, with nheads = 32. The peer's q rotation stays as it is, and each device runs one `window_out_rot`.

The key norm moves from right after `wkv` to the `qkv_prep` position, after the angle upload. It moves only when `qkv_prep` will run (`defer_kv_norm`: flag on, grouped rotations, and a key row that is not already normalized). Nothing reads `kv` in between: the only work there is the host `stage_upload` and the `o` / `packed` allocations.

Not fused, and why:
- **q norm with q rotation:** the `wq_b` GEMM sits between them (§1).
- **Output rotation with the attention core:** it would need to change `fast_pv_g` / `fast_pv_g2` (the attention-core branch's kernels, out of scope).
- **`hop_interleave_split`, compressor:** other files and branches.

**Several rows per block** for small C1 batches would not help. The q/key norm is one serial chain per row (below), and those chains already run in parallel across SMs. Packing rows into one block keeps each chain the same length, adds barriers, and does nothing for latency. So it is not done.

## 3. Exactness, operation by operation

**Norm (`norm_row<RoundInput, Width, Threads>`, used by `normalize_rows_v2` and `qkv_prep`'s key blocks).** `normalize_rows` has no reduction tree to preserve. Each thread writes `squares[j] = __fmul_rn(v, v)` with `v = bf16(x[j])`, and then **thread 0 adds them serially in feature order**: `sum = 0; sum = __fadd_rn(sum, squares[j])` for j = 0 … width−1. Then `inv = __fdiv_rn(1, __fsqrt_rn(__fadd_rn(__fdiv_rn(sum, width), 1e-20)))`, and each element becomes `bf16(__fmul_rn(__fmul_rn(v, inv), gamma[j]))`, stored in place (and to `remote`). The new code keeps every one of these operations, with the same `_rn` intrinsics, the same order and the same rounding points:
- **Squares:** element-wise, so the thread partition (256 → 128 threads in the key blocks) changes nothing.
- **Sum:** thread 0, same order, starting from `0`. The loop is fully unrolled so the `LDS.128` loads run ahead of the `FADD` chain. `__fadd_rn` is never reassociated or contracted. The SASS has 1,280 dependent FADDs (plus the ε add) and no FFMA in the chain.
- **Scale:** identical expression. The only change is that `v` and `gamma[j]` come from registers loaded in phase 1 instead of being reloaded from global memory. That gives the same values: `x[j]` is written only in the last phase, by the thread that read it, and `gamma` is read-only.
- **`remote`:** stored right after the in-place store, with the same value and the same row offset (`blockIdx.x × 1280`). The null check is per call, as before.

**Window packing (key blocks of `qkv_prep`).** `transform_heads` reads the stored norm output back as `bf16(data[j])`. The fused kernel applies `bf16()` to the same `out` value in the same way, so the result is identical by construction (it is also idempotent). The rotation (`head_rotate`) is `transform_heads`' code verbatim: threads 0–31, pair `k = 448 + 2t`, the angle row of key row r (`blockIdx / nheads` there with nheads = 1, so r), `s = f.x`, `row[k] = bf16(__fsub_rn(__fmul_rn(a, f.y), __fmul_rn(b, s)))` and `row[k+1] = bf16(__fadd_rn(__fmul_rn(a, s), __fmul_rn(b, f.y)))`. The QDQ (`head_quant`) is also verbatim: 64-column groups over `quant_cols = 448`, one warp per group, lanes j and j+32, `fmaxf` from 1e-4, the `__shfl_xor_sync` 16…1 tree, `scale` from the exponent bits, `__fdiv_rn`, an E4M3 round trip, and the plain `*` (no add follows, so there is nothing to contract). Block size 128 is the same as `transform_heads`, so even the warp-to-group assignment matches. The store is `window[j] = __float2bfloat16_rn(row[j])`. As in `transform_heads` with a window, `kv` itself keeps the normalized, unrotated values, which `apply_span`'s compressor path reads.

**q rotation (head blocks of `qkv_prep`) and output rotation (`window_out_rot`).** Both call `head_block`. It is `transform_heads`' body for `window == null`, with `blockIdx.x` replaced by the logical block index `b`:
- the angle row is `b / nheads`, exactly as before;
- groups are 0 for q and 32 with inverse rotation for the output, over all 512 columns;
- the store is `data[j] = row[j]`.

The logical head blocks come in `transform_heads`' order (b = row × nheads + head).

**Window rows.** This is `window_rows`' copy: 64 `uint4` per row, read from the same pair table. The copies and the output rotation touch disjoint memory (ring rows vs `o`). In the old sequence they are consecutive launches on one stream with nothing between them, so one launch is equivalent.

**Order and visibility.** Each fused launch replaces a run of consecutive launches on the same (legacy) stream, and no other work is enqueued in between. Within a launch, the key blocks and the q blocks touch disjoint buffers. The upload-stream ring slot holding `freqs` is held (`step_freqs`) until after the output-rotation launch, as before.

## 4. Tests (CPU only)

- `cargo test --release --features recipe-prefill,flashinfer-prefill` (`CARGO_TARGET_DIR=/tmp/ds4-qkv-prep-target`, `CUDA_HOME=/usr/local/cuda`, `WW_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff`): **298 passed, 86 ignored** (main binary); 10 passed, 1 ignored (`hop_fusion_stage0`). New tests, in `src/attention_qkv_prep_tests.rs`:
  - `qkv_prep_fuse_flag_accepts_only_one`: only exact `"1"` enables the flag.
  - `qkv_prep_dispatch_launches_and_plan`: the launch sequence with the flag off and on, with and without window pairs, and off the rotation route. Off: 6 → on: 3 per layer, 240 → 120 per 40 layers. It also checks:
    - the `defer_kv_norm` and `fused_tail` gates;
    - the native launch geometry (`ds4_attn_qkv_prep_plan`) for rows 1/6/10/36/48/128 × 32/64 heads × 0/rows/2·rows pairs;
    - that the plan rejects invalid shapes.
  - `cuda_qkv_prep_fuse_matches` (ignored, GPU; §6 step 1).
- `env -u SHELLOPTS bash tests/run_moe_pressure.sh /tmp/ds4-qkv-prep-target/release/build/ds4-flash-rs/<hash>/out/libds4.a`: exit 0. The printed "could not retire" lines are the expected outputs of the injected-failure cases.
- Secrets: `git diff candidate/r75 | grep -n 'sk-'` finds nothing.

## 5. SASS (sm_120f, `-O3`, the cargo-built `attention.o`)

| Kernel | Registers | Shared (static) | Spills (LDL/STL) | SASS instructions |
|--------|-----------|-----------------|------------------|-------------------|
| `normalize_rows<true>` (old, unchanged) | 26 | 1,040 B + dynamic width × 4 | 0 | 376 |
| `transform_heads` (old, unchanged) | 32 | 3,072 B | 0 | 608 |
| `window_rows` (old, unchanged) | 40 | 1,024 B | 0 | 96 |
| `normalize_rows_v2<1280, 256>` | 34 | 6,160 B | 0 | 1,904 (the unrolled serial sum: 1,280 FADD + 320 LDS.128) |
| `qkv_prep` | 34 | 3,088 B | 0 | 1,384 |
| `window_out_rot` | 40 | 3,072 B | 0 | 536 |

- **Old kernels:** the SASS of `normalize_rows<false/true>`, `transform_heads` and `window_rows` is byte-identical to the r75 build (instruction text hashed per function).
- **First-cut finding (old serial sum):** the old `normalize_rows` sum loop is unrolled by 16 with `LDS.128`, but every 16-element step waits for its own loads, so each iteration pays the full shared-load latency. A chunked prefetch with `#pragma unroll 1` was tried first. ptxas sank the next chunk's loads behind the FADDs, so it gave no overlap. The shipped version fully unrolls the loop, and the loads then interleave several float4s ahead of the chain.

## 6. GPU commands (GPU owner)

1. **Identity.** Run with no server and one inference GPU:
   ```sh
   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 CUDA_HOME=/usr/local/cuda \
     WW_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff \
     WW_TEST_DEVICE=0 cargo test --release --features recipe-prefill,flashinfer-prefill \
     cuda_qkv_prep_fuse_matches -- --ignored --nocapture
   ```
   - **Cases:** rows 1 / 6 / 36 / 48 / 128.
     - q norm: `remote` null (the landing must keep its canary) and non-null (landing = the stored `qr`).
     - `qkv_prep` against kv norm + q rotation + window packing, for 64 heads (single GPU) and 32 (the TP owner half), with real rotary angles at ~404k on both RoPE bases.
     - `window_out_rot` against `window_rows` + output rotation, with out-of-order ring slots.
   - **Inputs:** they include ±0, subnormals and non-BF16 values.
   - **Compared bit for bit:** `qr`, the TP landing, `q`, `kv`, `packed`, `o` and the ring. Every buffer has a canary tail that must survive.
   - **Expected output:** `qkv prep fuse: N outputs bit-identical`. Stop if it fails.
2. **A/B: C / X / C**, one boot per arm, in one session, at 600 W, on a fresh prefix tier, with production.env + `WW_STEP_TIMING=1 WW_MOE_STATS=0`. **Two samples at most** per workload.
   - **Arms:**
     - C = production r73 on an image built from this branch, flag unset;
     - X = C + `WW_QKV_PREP_FUSE=1` (override.yml passes the bare key);
     - C again.
   - **Per boot:**
     - prime;
     - C6 404k: `tools/long_decode.py --clients 6 --output 768 --rounds 2`;
     - C1 404k: `tools/long_decode.py --clients 1 --output 768 --rounds 2`;
     - 25k: `tools/edit_scaling.py --clients 6 --waves 2 --vary 7`.
3. **Gates:**
   - `rows[*].sha256` identical in every arm and workload;
   - no Xid, core or fatal line, watchdog silent;
   - C1 step ≤ min(C, C′) − 0.2 ms;
   - C6 `forward_ms` −0.25 or better (quote the ±8 % band for tok/s);
   - 25k within the C–C′ band.
4. **nsys gate.** One light capture of C and of X (`WW_NVTX=1`, the r73 `nsys-light.yml`).
   - **Commands:** `nsys_idle_ledger.py <sqlite> --layers --pairs --json ledger.json`, then `benchmarks/harness/analysis/nsys_path_families.py ledger.json`. The q/kv prep family now includes `normalize_rows_v2`, `qkv_prep` and `window_out_rot`, and `nsys_families.py` matches them too.
   - **Gate:**
     - the q/kv prep family on the path is **−0.3 ms at C6 and −0.25 ms at C1**;
     - launches per layer in the family go from 6 to 3, i.e. `normalize_rows` + `transform_heads` + `window_rows` = 240 per forward pass in C, and `normalize_rows_v2` + `qkv_prep` + `window_out_rot` = 120 in X (count with `nsys_phase_shapes.py`).
     - Also report µs per launch: q norm (C ≈ 4.6 µs, from 0.370 ms / 80 launches of both norms); `qkv_prep` against the old kv norm + q rotation + window packing; `window_out_rot` against `window_rows` + output rotation.
5. **Promotion** follows the keep-gains rule. Add `WW_QKV_PREP_FUSE=1` to production.env, move the key in `gen_override.py` from EXTRA to the production keys, then update override.yml, the profile, `engine.md`, and the `~/llm` template (+ `sync` ×2).

## 7. REVIEW-CHECKLIST (self-audit)

**Default path**
- [x] Flag unset: the dispatch takes the old calls with the old arguments, in the old order. `defer_kv_norm` is false, so the key norm stays right after `wkv`. Old kernel SASS is byte-identical (§5).
- [x] Parse: only exact `"1"` (unit test).

**Exactness**
- [x] The norm sum is still serial in thread 0, in feature order, from 0, with `__fadd_rn`. Phase-1 values are reused from registers, and they are the same values (§3).
- [x] The rotation, QDQ and stores are verbatim copies of `transform_heads`, with the same 128-thread block, angle-row index and group mapping.
- [x] `remote`: same value, same offset, stored right after the in-place store, in one launch on the same stream. `crate::hop::note_direct` still records `qr`.
- [x] `kv` keeps the normalized, unrotated values (the compressor input), as `transform_heads` with a window leaves it.
- [x] Each fused launch replaces consecutive same-stream launches with no interleaved work. The upload-stream `freqs` slot is held until after the last reader.
- [x] Identity test: rows 1–128, 64/32 heads, `remote` null and non-null, canaries on every output.

**Resources**
- [x] 0 spills, 0 stack, ≤ 40 registers, ≤ 6.2 KB static shared memory.

**Scope**
- [x] Only new kernels plus dispatch in `forward_group`, `graph_head`, `graph_tail` and `forward_group_tp`. None of the attention-core-a or indexer-topk-batch kernels were touched.
- [x] The prompt paths are unchanged: `early_kv` (`WW_REUSE_QUANT`) is never re-normalized, because `defer_kv_norm` requires no early key, and the rotation route requires `!target_prefill`. The non-grouped paths keep `normalize_rows` for the key, and the q norm uses v2 there when the flag is on (same arithmetic).
- [x] TP path: the owner's `qkv_prep` uses nheads = 32. The peer's q rotation keeps `transform_heads`. The peer table upload moved ahead of the owner's window launch, which reorders host enqueues on different devices only.

**Tooling**
- [x] `gen_override.py` EXTRA has the bare `WW_QKV_PREP_FUSE`; override.yml regenerated (+1 line, byte-stable on rerun).
- [x] `nsys_path_families.py` and `nsys_families.py` map the new kernel names into q/kv prep.
- [x] `docs/engine.md` row.

## 8. Doubts

1. **Expected gain is an estimate.** At C1 the old family is about 4.6 (q norm) + 4.6 (kv norm) + 2.3 + 2.3 (rotations) + 0.8 (window rows) + 2.3 (output rotation) ≈ 17 µs per layer, plus 5 kernel→kernel gaps of 0.2–0.4 µs. The fused estimate is ~3 (q norm v2) + ~3 (`qkv_prep`, bound by the 512-long key chain) + ~2.5 (`window_out_rot`) ≈ 8.5 µs plus 2 gaps. That gives roughly −0.3 ms per C1 step if every launch is on the path, but none of these numbers has been measured.
2. **The serial chain is the floor.** The 1,280-term `__fadd_rn` chain takes ~5k cycles (~2 µs) whatever the loads do. Only a different summation order could shorten it, and that would change results. Because the order must not change, the q norm cannot go below ~2–2.5 µs.
3. **The key norm now runs after the angle upload.** On the upload stream the legacy stream already waits for the slot before the q rotation, so this adds no wait. If the slot upload were ever late, the key chain (previously hidden ahead of the wait) would now sit behind it, which would hurt only in that case.
4. **`window_out_rot` with few pairs:** the copy blocks idle 64 of 128 threads. That is irrelevant at these sizes.
5. **Not GPU-validated.** The identity test is the gate, before any A/B.
