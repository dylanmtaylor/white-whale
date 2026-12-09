<!-- status: rejected
conclusion: Expert epilogue fusion and drafter expert grouping (`WW_EXPERT_EPILOGUE_FUSE`, `WW_DRAFT_EXPERT_GROUP`); not live.
link: ../../benchmarks/reports/r77-warm-kernels-20261207.md
-->
# Expert epilogue fusion and drafter expert grouping (2026-12-07)

Two default-off, bit-exact flags on branch `experiment/expert-epilogue` (base `main` 3731f84 = production r75):

- `WW_EXPERT_EPILOGUE_FUSE=1`: the target's expert passes fuse their split-K epilogues into the two `project` launches, and the waiting decode layer's `scatter_peer` + `finish` become one kernel.
- `WW_DRAFT_EXPERT_GROUP=1`: the drafter's MTP-stage expert groups get the same epilogue fusion, plus the inline descriptor write folded into the input rotation.

Inputs: r75 report §7 "Plateau estimate" (drafter experts grouped + expert epilogues, ~1.0 ms C6 / 0.45 C1), the r73 kernel roofline rows #2, #14 and (11)/(12), and the grid-fit and fetch-hiding designs. Nothing here was run on a GPU. The A/B plan and gates are in §8.

## 1. Launch inventory today (main 3731f84)

### 1.1 One resident expert pass (`launch_fused`, `native/moe.cu:378-390`)

| # | Kernel | Launch (main) | Grid | Work |
|---|---|---|---|---|
| 1 | `rotate_input<Gate, paired>` | `moe.cu:385` | (H/512, rows, 2) | x → scale ⊙ x → Hadamard → half, for gate and up |
| 2 | `project<Gate, mcg, paired>` | `moe.cu:386` | (I/64, jobs, 2·splits) | EXL3 GEMV, split-K partials (fp32) for gate and up |
| 3 | `prepare_down` | `moe.cu:387` | (I/512, rows) | sum 8 gate + 8 up partials, round to half, Hadamard, scales, SwiGLU (half), down input scale, Hadamard, half |
| 4 | `project<Down, mcg>` | `moe.cu:388` | (H/64, jobs, splits) | down GEMV, split-K partials |
| 5 | `rotate_output<Down>` | `moe.cu:389` | (H/512, rows) | sum the partials, round to half, Hadamard, scale, route weight, store to the rank slot (or compact row) |

The two fusions the brief proposes as examples were already done before this branch. `prepare_down` already folds the gate+up split-K reduce, both output rotations, the activation and the down input rotation into one kernel. `rotate_output` already folds the down reduce, rotation, scale, route weight and scatter.

What was left were the **kernel boundaries** between `project` and its row kernel (twice per pass), the descriptor write, and `scatter_peer` + `finish`.

### 1.2 One waiting decode layer (`forward_resident`, production flags)

| Step | Where (main) | Launches |
|---|---|---|
| Descriptor build, primary | `moe.rs:~5000` → `build_decode_descriptors_fast` (`moe.cu:1355`) | 1 (+1 `fetch_split_view` `moe.cu:1050` when split) |
| Primary pass | `moe.rs:5053` → `ds_moe_run_resident_grid` | 5 |
| Peer build + pass (peer device) | `moe.rs:5083` | 1 + 5 |
| Late pass per split device | `moe.rs:5128 / 5163` (`fetch_split_build` view + build, `fetch_split_pass`) | 2 + 5 |
| Peer collect | `moe.rs:5222` → `ds_moe_peer_collect`: copy + `scatter_peer` (`moe.cu:2594`, one launch per 256 rows) | 1 |
| Finish | `moe.rs:5308` → `finish<6>` (`moe.cu:1647`) | 1 |

The counts do not depend on rows, apart from the per-256-row scatter. The rows only set grid.y of the row kernels and the jobs.

| | C1 (8 rows, 48 routes) | C6 (~40 rows, ~240 routes) |
|---|---|---|
| Per layer, no split, today | 14 | 14 |
| Per layer, fused | **9** | **9** |
| Per split device | +7 today / +5 fused | same |
| Per step (40 MoE layers) | −200 launches (of 3,777 at C1) | −200 |

**Production collects through the fused hop** (`WW_HOP_FUSION=staging,tp,collect`, `ds_moe_peer_collect_fused`). That path keeps `scatter_peer` (from the collect landing) + `finish` (§2.3), so in production only the projection epilogues fuse: per layer 14 → **10**, **−160 launches per step** (+ −2 per fetch-split late pass). The −200 above applies only to layers that take the copy collect (fused collect disabled or fallen back). `resident_layer_launches` models the copy collect.

These numbers are the CPU test `expert_epilogue_launch_accounting`: `resident_layer_launches(fuse, passes, builds, peer_rows)` = builds + passes × (5 or 3) + scatter + 1.

### 1.3 Drafter (DSpark MTP head; `draft.rs` → `moe::draft_forward` → `forward::<128, 3>`)

- **One stage.** Per MTP stage (3 per drafter forward) the drafter's MoE is host-routed:
  - router `linear_dev` and the shared expert (untouched);
  - then `Placement::run` (`moe.rs:6965`) → `Dispatch::run_group` (`moe.rs:6726`) → `ds_moe_run_dev` (`moe.rs:6871`).
- **Already grouped.** Each stage is **one group**, not one per expert: all of the stage's routes go into one call, expert-major, with 16-row jobs. They split only above 64 distinct experts or 256 rows (`group_shape`, `MAX_GROUP_EXPERTS`).
  - In the r75 C1 trace the drafter's `project` grids are `g36x{7..13}x16` under the `ep_hot` NVTX range, about 3 per step.
  - The `g36x1x16` shapes the roofline (#14) attributed to the drafter are under `res_launch`. They are the **target's fetch-split late passes** with one fetched expert (grid fit = 1 job).
  - So the drafter was already grouped within each layer. Cross-layer grouping is impossible: stage s+1's input is stage s's output.
- **Launches per stage.** `write_descriptors` (`moe.cu:1731`, inline descriptors, production default) + the 5 pass kernels (`moe.cu:1746`) + `finish<3>` (`moe.rs:8266`) = **7**.
- **With `WW_DRAFT_EXPERT_GROUP=1`:** `rotate_input_staged` + 2 fused projections + `finish` = **4**. That is −9 launches per drafter forward (C1 and C6 alike: `WW_BATCH_DRAFT=1` runs one forward per step).

## 2. What changed

### 2.1 Fused projections (`native/moe.cu`)

- **Shared bodies.** `project` → `project_tile` (`moe.cu:99`), a force-inlined device function, plus a one-line `project` kernel (`:173`). `rotate_output` → `rotate_output_row` (`:235`) and `prepare_down` → `prepare_down_row` (`:291`). `rotate_input` → `rotate_input_at` (`:200`).
  - The standalone kernels call these bodies.
  - **The SASS of every pre-existing kernel is byte-identical to main**: all 33 `project`/`rotate_*`/`prepare_down`/`finish*`/`scatter_peer*`/`write_descriptors` functions were diffed instruction by instruction. The default path is unchanged.
- **`project_gate_up_fused` (`:377`)** and **`project_down_fused` (`:392`).**
  - `project_tile` first, unchanged.
  - Then `last_arrival` (`:356`): `__threadfence`, `__syncthreads`, thread 0 `atomicAdd` on the group counter. The last arrival `atomicExch`es it back to 0 and `__threadfence`s again.
  - The last CTA of a group runs the standalone row body for its job's rows, one warp per row (`r = warp; r < count; r += 4`), over the group's 128 features (lane l: features 4l..4l+3). Partials are read with `__ldcg` (L2; the bits are the same).
  - Group = (job, 128-feature block): blockIdx.x pairs (2b, 2b+1), since a CTA covers 64 columns.
  - Arrivals: 2 × splits for down; 2 × 2·splits for the paired gate+up, since `prepare_down` needs both gate and up.
- **Down input buffer.** The gate+up kernel's down input goes to `rotated + 2·rows·H` halves, **not** over the gate/up input as `prepare_down` does: other jobs' CTAs may still be reading their input.
  - It fits the existing work region: per row 2·H + I halves = 25,088 B ≤ 2·I floats + H halves = 28,672 B. A `static_assert` in `launch_fused` guards it.
  - All three callers (`ds_moe_run_resident_grid`, `ds_moe_run_dev`, `graph_run`) pass the start of that region. **No scratch size change** (Rust `ensure_scratch` / preflight sizes untouched).
- **Counters.** `epilogue_counters` (`:595`): one zeroed block of `EPI_COUNTERS` = 1,024 jobs × (18 + 40) × 4 B = 232 KiB per (device, stream), for gate/up and down.
  - The block is a plain `cudaMalloc` (meminfo-tracked by `release_trace.cuh`) plus a `cudaMemsetAsync` on that stream, on first use, never freed. A thread-local cache keeps the hot path lock-free.
  - Refused (standalone fallback, counted in `ds_expert_pass_counts[3]`) inside a decode-graph capture, while the stream is capturing, on allocation failure, or for a grid above 1,024 jobs.
  - Self-resetting: each group's last CTA leaves its counter at 0 for the next launch on the stream.
- **Registers.** The first build of the fused kernels used 48 registers, which would cut residency from 12 to 10 CTAs/SM on the bandwidth-bound projection. `__launch_bounds__(128, 12)` keeps them at **40 registers, 0 spills, 0 stack** (`ptxas -v`), the same 12 CTAs/SM as `project`.
  - Main-loop instruction classes are identical to the standalone `project` (HMMA 6, LDG.E 12, LD.E 6 static).
  - The tail adds 56–60 `LDG.E.STRONG.GPU` (the `__ldcg` partial loads), the Hadamard `SHFL.BFLY`s and 4 bytes of shared memory.
- **The plan.** `pass_plan` (`:546`) / `plan_for` (`:634`) is the single source of the kernel sequence. `launch_fused` (`:676`) switches over it, and `ds_expert_pass_plan` exposes it to the CPU tests.
  - The target family (MUL1 codebook, `mcg = 0`) follows `WW_EXPERT_EPILOGUE_FUSE`; the drafter (`mcg = 1`) follows `WW_DRAFT_EXPERT_GROUP`.
  - `ds_expert_epilogue_force` / `ds_draft_expert_group_force` override the environment for tests.
- **Graphs.** Captured MoE graphs (`WW_MOE_CUDA_GRAPH`, off in production) keep the standalone plan explicitly.

### 2.2 Drafter descriptor fold

`rotate_input_staged<capacity>` (`:504`) takes the same `__grid_constant__ Descriptors<capacity>` that `write_descriptors` took:
- block (0,0,0) stores jobs and routes exactly as `write_descriptors` did;
- every block rotates its row from the parameter copy of the routes (the same values the device copy holds).

`ds_moe_run_dev` (`:2033`) uses it when the plan is staged: drafter, flag on, inline descriptors at ≤ 8 / 64 / 256 rows. The copied-descriptor path (> 256 rows, or `WW_MOE_INLINE_METADATA=0`) keeps its `cudaMemcpy` and only fuses.

### 2.3 Gathered finish (`WW_EXPERT_EPILOGUE_FUSE=1`, waiting decode path)

- **Native.** `finish_gather<top_k>` (`moe.cu:441`) takes a `__grid_constant__` map `short src[1024]`:
  - −1 = the slot this device wrote;
  - otherwise the compact row that `scatter_peer` would have copied into that slot.
  - Entry points: `ds_moe_peer_collect_copy` (copy only, the same `peer_collect_copy`) and `ds_moe_finish_gather` (validates the map and `count == tokens·H`).
- **Rust (`forward_resident`).**
  - `gather_map::<K>` (`moe.rs:5694`) builds the map from the peer's collect order (`ordered`, the same order as `destinations`).
  - `collect_finish_plan` (`moe.rs:5727`) picks `[CollectCopy, FinishGather]` only when the flag is on, the layer has peer rows, there is no CPU-expert combine (it writes `weighted` between collect and finish), and the map fits (≤ 1,024 slots = 170 tokens at top-6).
  - The compact destination is retired after the finish is enqueued (`moe.rs:5345`).
- **Not covered:**
  - the fused hop collect (`WW_HOP_FUSION=…,collect`, **production**: r71 onward runs `staging,tp,collect`). R4-9 §10.12 keeps today's kernels there, so in production the gathered finish only runs on layers whose fused collect falls back to the copy collect;
  - the no-wait path's `ds_moe_peer_collect_dev_n` (not production);
  - the prompt path, which already has `finish_peer` / `WW_FUSED_FINISH`.

## 3. Exactness

1. **Partials.** Every fused CTA executes `project_tile`, the body of `project`, with the same template arguments, inputs and job → CTA mapping. Partials are stored to the same addresses. The MMA sequence per accumulator is a dependency chain in k-tile order that no compiler may reorder; only register allocation differs under the launch bound.
2. **Reduce + epilogue.**
   - The last CTA runs `rotate_output_row` / `prepare_down_row`, the code the standalone kernels now call. Each output element is computed from the same per-element operations: `v = 0.f; v += p[0]; … v += p[splits−1]` (same order from +0.0), `__float2half` rounding, the 128-wide Hadamard (`had`: lane l owns elements 4l..4l+3 of the block; the same butterfly, `__shfl_xor` order and `HAD_SCALE` multiply), the same half scales / SwiGLU / `__fmul_rn`.
   - The warp → (row, 128-block) mapping differs from the standalone grid (there, blockIdx.x·4 + warp = block). But `had` depends only on which 128 elements form the block and on the lane → 4-element mapping, and both are the same.
   - `__ldcg` changes the cache level of the load, not its bits. `moe.cu` is compiled without `--use_fast_math` (build.rs gives it only the recipe defines), and `had`'s adds and final multiply have no contraction opportunity, which is unchanged.
3. **Visibility.** The writer side is stores, `__threadfence`, `__syncthreads`, then a device-scope `atomicAdd`. The reader side is the atomic result, `__syncthreads`, `__threadfence`, then L2 loads. This is the CUDA `threadFenceReduction` pattern. The reader cannot see a stale L1 line: `ld.global.cg` bypasses L1, and a group's partial lines (512-byte aligned, rows of one job) are read by exactly one CTA.
4. **Coverage.**
   - Every real row belongs to exactly one job, so it gets exactly one epilogue per 128-block.
   - Padded rows (output −1, no job) are skipped, as in `rotate_output`. Their down input is never written, and no real job reads it.
   - Padded jobs exit before arriving (count 0), and their groups have no epilogue. Grid fit launches only real jobs.
5. **Aliasing.**
   - Gate+up epilogues write the down input to a separate region, so no CTA reads a gate/up input that an epilogue overwrote.
   - The down epilogue writes `weighted`, which no `project` CTA reads.
6. **Descriptor fold.** The same bytes reach `jobs` / `routes` before the next kernel boundary. The fold's own rotation reads the parameter copy, which holds the same values.
7. **Gathered finish.** `scatter_peer` is a bit move. `finish` sums slot r = 0..K−1 from 0.f with `__fadd_rn`, then adds the shared output and rounds to BF16. `finish_gather` adds the same 32-bit values (from the slot, or from the compact row the scatter would have copied there) in the same order with the same ops. The map is checked injective (`gather_map` refuses a slot with two rows, a rank ≥ K or a token ≥ batch).
8. **Default path.** The SASS of all pre-existing kernels is identical (§2.1). With both flags unset, the plan is the old sequence and the Rust collect/finish path is unchanged.

## 4. Expected effect

- **Launch overheads.** C1: −160 target launches in production (−200 with the copy collect, §1.2) and −9 drafter launches per step, 4.5 % of 3,777. At a measured ~2–5 µs per row-kernel launch (prepare_down 6.9, rotate_output 2.7 µs at C1; 18.9 / 7.4 at C6, roofline #2) and ~1 µs per `scatter_peer`, the epilogue family is 0.68 ms (C1) / 1.43–1.82 ms (C6) on the critical path today.
- **The reduce work does not disappear: it moves into the projection's tail.** It runs in parallel over ~jobs × (18 + 40) last-arrival CTAs instead of one row grid, and it overlaps the remaining CTAs' weight streaming. What goes away is the launch gap, each row kernel's ramp and the `weighted` round trip of the scatter.
- **Estimate:** −0.2 to −0.45 ms C1 and −0.6 to −1.0 ms C6 combined (the r75 plateau estimate is ~1.0 / 0.45). The risk is the projection's tail (§9).

## 5. Tests (run here)

- **CPU suite.** `CUDA_VISIBLE_DEVICES="" cargo test --release --locked --features recipe-prefill,flashinfer-prefill`: **305 passed** (bin), 90 ignored; 10 passed (lib).
  - `expert_pass_plan_sequences`: the kernel sequence for all four flag combinations, target / drafter, inline / device descriptors, grid 1,024 / 1,025, counters refused. Each family follows only its own flag. Invariants: one rotation first, gate+up before down, fused ⇔ no standalone row kernels.
  - `expert_epilogue_launch_accounting`: the `collect_finish_plan` sequences (CPU-combine and map-refused fallbacks, no-peer-rows) and the per-layer launch counts in §1.2.
  - `gather_map_reproduces_the_scatter`: random top-6 routes at 1–48 tokens, the odd-expert half as peer rows, single and fetch-split collect orders. A CPU model of scatter + finish against the gathered sum (bf16 rounding included) must give identical bits. Also checks the refusals: duplicate slot, rank ≥ K, token ≥ batch, > 1,024 slots.
- **Mock harness.** `env -u SHELLOPTS bash tests/run_moe_pressure.sh <libds4.a>`: exit 0, all scenarios, plus the new case `expert-epilogue`. It records the launch grids:
  - resident pass: 5 → 3 launches (projection grids unchanged) on two consecutive passes, grid 1,025 falls back (refusal counted);
  - drafter group via `ds_moe_run_dev`: 6 → 3 (`rotate_input_staged` has `rotate_input`'s grid);
  - each flag leaves the other family alone;
  - gathered finish: 1 launch on the finish grid, bad count or map index rejected with no launch.
- **SASS.** All new kernels: 0 spill stores/loads, 0 stack. Fused projections at 40 registers (= `project`); `finish_gather` 24 / 32; `rotate_input_staged` 22–40. The pre-existing kernels are byte-identical to main.
- **GPU (ignored, not run here):**
  - `cuda_expert_epilogue_fuse_matches` (moe.rs). Synthetic slots; tokens 1 / 6 / 36 / 48; single, parity 0/1 staged (peer layout), fetch-split first and late passes; padded and fitted grids; **each visible device** (run with `CUDA_VISIBLE_DEVICES=1,2`). Standalone vs fused twice (a counter left non-zero would break the second run) must give bit-identical `weighted`. Then the gathered finish against device copy + `ds_moe_finish`, with the peer slots of `weighted` poisoned. Asserts that fused passes actually ran and that none were refused.
  - `cuda_draft_expert_group_dev_matches` (moe.rs). `ds_moe_run_dev` with the drafter's MCG codebook (128 experts top-3) and the target's (384 top-6), tokens 1 / 9 / 27 / 54 / 100 (inline capacities 8 / 64 / 256 and the copied path), splits 8 and 2, inline on/off; standalone vs fused twice.
  - `cuda_draft_expert_group_matches` (draft.rs, needs `WW_TEST_PACK`). The checkpoint drafter end to end: `forward_logits` (factored out of `propose_many`, no behaviour change) and `propose_many`, flag forced off/on; all logits words and the proposals must be identical.

## 6. Arena v2

Both flags are allow-listed as `Either`, with the audit in `src/decode_arena_v2.rs`:
- No new arena slice, side stream, copy engine or peer access.
- The fused kernels use the same `DeviceCache` scratch (outside the arena) on the same stream, plus a persistent counter block.
- The gathered finish reads the peer-collect destination (pooled or ring: the v1 bypass) and `weighted`, on the owner's legacy stream, where `scatter_peer` + `finish` did. The destination is retired after the finish.
- To confirm on the GPU: one `WW_DECODE_ARENA_POISON=1` boot of X2.

## 7. Commands

Identity first (one inference GPU, then both; no server):

```bash
cd /tmp/ds4-expert-epi
export CARGO_TARGET_DIR=/tmp/ds4-expert-epi-target CUDA_HOME=/usr/local/cuda \
  WW_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff CUDA_DEVICE_ORDER=PCI_BUS_ID
F="--release --locked --features recipe-prefill,flashinfer-prefill"
WW_FAST_BUILD=1 CUDA_VISIBLE_DEVICES=1,2 cargo test $F cuda_expert_epilogue_fuse_matches -- --ignored --nocapture
CUDA_VISIBLE_DEVICES=1 cargo test $F cuda_draft_expert_group_dev_matches -- --ignored --nocapture
WW_TEST_PACK=/mnt/models/dsv41-flash-exl3 WW_DRAFTER=code CUDA_VISIBLE_DEVICES=1,2 \
  cargo test $F cuda_draft_expert_group_matches -- --ignored --nocapture
# regression: the grid-fit and fetch-split identities still hold with the flag on
WW_FAST_BUILD=1 WW_EXPERT_EPILOGUE_FUSE=1 CUDA_VISIBLE_DEVICES=1 cargo test $F cuda_expert_grid_fit_matches -- --ignored --nocapture
WW_FAST_BUILD=1 WW_EXPERT_EPILOGUE_FUSE=1 CUDA_VISIBLE_DEVICES=1 cargo test $F cuda_fetch_split_matches_single_pass -- --ignored --nocapture
```

## 8. A/B plan (GPU owner; r73/r75 protocol, 2-sample cap)

1. **Image:** `cargo build $F && docker build -t ds4-flash-rs:tp2-epi-20261207 .` With both flags unset, the image runs today's kernels (byte-identical SASS), so C is production on the candidate image.
2. **Bracket C / X1 / X2 / C2**, one boot each, in this order, at 600 W.
   - X1 = `WW_EXPERT_EPILOGUE_FUSE=1`; X2 = X1 + `WW_DRAFT_EXPERT_GROUP=1`.
   - Each boot: fresh prefix tier, `WW_STEP_TIMING=1`, prime; C6 404k `tools/long_decode.py --clients 6 --output 768 --rounds 2`; C1 404k `--clients 1 --rounds 2`; 25k `tools/edit_scaling.py --clients 6 --waves 2 --vary 7`.
   - With r75's `session.sh` / `check.py` copied into a new results directory `$O`:
   ```bash
   W=/tmp/ds4-expert-epi; IMG=ds4-flash-rs:tp2-epi-20261207
   C="WT=$W,WW_IMAGE=$IMG,WW_STEP_TIMING=1"
   env -u SHELLOPTS bash $O/session.sh "C:abx,$C,$K" "X1:abx,$C,WW_EXPERT_EPILOGUE_FUSE=1,$K" \
     "X2:abx,$C,WW_EXPERT_EPILOGUE_FUSE=1,WW_DRAFT_EXPERT_GROUP=1,$K" "C2:abx,$C,$K"
   ```
   `$K` is r75's check-token list. Two samples per measured phase, no more; quote the ±8 % band.
3. **nsys light gate:** one boot each of C and X2 with `WW_NVTX=1` and `nsys-light.yml` (6 s C6 + 2.5 s C1).
   - Run `nsys_idle_ledger.py --layers --pairs --json`, then `nsys_path_families.py` (taught the new kernel names on this branch) and `nsys_phase_shapes.py`.
   - Fused kernels count in `expert pass project (target)`, so compare **project + epilogues together**: GC-c6 18.82 + 1.83 (r73) / r75 GXALL-c6 12.91 + 1.43.

**Gates:**
- **sha256 identity:** `rows[*].sha256` identical in C, X1, X2 and C2 for prime, C6, C1 and 25k.
- **Launch count:** nsys kernels per step −160 or more (X1) / −169 (X2) against C (production fused hop collect; −200 / −209 only with the copy collect).
  - No `prepare_down` / `rotate_output` in `res_*` ranges (X1) or `ep_hot` (X2).
  - `scatter_peer` + `finish` stay in `res_finish` / the collect: production's fused hop collect keeps them (§2.3). `finish_gather` appears only on layers whose fused collect fell back.
  - `write_descriptors` gone from `ep_hot` (X2).
- **nsys families (C6 traced):**
  - `project (target)` + `epilogues` ≤ C − 0.4 ms;
  - `tail: drafter experts` ≤ C − 0.1 ms (X2);
  - nothing else on the path worse by > 0.2 ms (C6) / 0.05 ms (C1).
  - Look at `project_*_fused` µs per launch against `project`: the tail cost (§9 doubt 1).
- **Speed:** C6 `forward_ms` ≤ min(C, C2) − 0.3; C1 step ≤ min(C, C2) − 0.1.
- **Health:** no Xid, core or fatal line; watchdog silent; fills ≤ 1.05×; 25k within the C–C2 band; one poison boot (`WW_DECODE_ARENA_POISON=1`) of X2 clean.
- **Promotion:** keep-gains rule. X1 and X2 are independent: X2 adds only the drafter.

## 9. REVIEW-CHECKLIST (self-audit)

- [x] Default path unchanged: SASS of every pre-existing kernel byte-identical to main; the flag-off plan is the old sequence; the Rust collect/finish is unchanged unless the flag is on.
- [x] Exactness: same row bodies, same reduce order and rounding points, same partials (§3); the counter is reset by the last arrival; `__ldcg` for cross-CTA reads; fence on both sides.
- [x] No aliasing: the down input lives outside the gate/up input (`static_assert` on the work region); epilogues write only `down` / `weighted`.
- [x] Padded rows and jobs: no arrival, no epilogue, no write (output −1 check kept).
- [x] Fallbacks: capture, counter allocation failure, grid > 1,024 jobs, CPU-expert layers, map > 1,024 slots, hop-fused collect: all keep today's kernels.
- [x] Registers 40 (= `project`), 0 spills, 0 stack; residency 12 CTAs/SM kept.
- [x] Counters per (device, stream): no cross-stream sharing; persistent, tracked by meminfo; first-use allocation not inside a capture.
- [x] Scratch layout and size unchanged (Rust preflight untouched).
- [x] Flags read once (native statics; Rust `ds_expert_epilogue_on`); bare keys in `gen_override.py` EXTRA; `override.yml` regenerated by the script (+2 keys); `docs/engine.md` rows; arena v2 allow-list.
- [x] `git diff --cached | grep -n 'sk-'`: no secrets.
- [ ] GPU identity tests, A/B and nsys gates: pending (GPU owner).

## 10. Doubts

1. **Projection tail.** The last group's epilogue runs after its weights stream. For the very last group of the grid, that tail is serial: up to 4 rows per warp × 8 splits × 2 (gate/up) of L2 loads, then two Hadamards. If the tail is longer than the saved gap (~2–3 µs per launch at C1), C1 could be flat. C6 has more groups to hide behind. Measure the fused kernels' µs per launch against `project` + the row kernel.
2. **L2 traffic pattern.** Today `prepare_down` reads the partials in one dense pass after all CTAs have finished. Now the reads are scattered over the projection's lifetime, while the weight stream is evicting L2. At C6 the partials are ~69 MB per layer (roofline #2) against a 128 MB L2, so some partial reads may go to DRAM instead of L2, and the epilogue would then cost more than the standalone kernel. The nsys family sum shows whether this happens.
3. **The drafter item is smaller than planned.** The plateau table's "drafter experts grouped" (−0.49 / −0.26 ms) assumed one job per launch. That premise is wrong (§1.3): the drafter was already grouped. What remains is 9 launches per step plus the epilogue fusion of three small groups, likely ≤ 0.1 ms. The rest of the drafter tail (0.51 / 0.72–0.95 ms) is the drafter's weight bytes. Its finish (1 launch per stage) could fold into the down epilogue with a per-token arrival counter, but only if every group of the stage takes the fused path. That was left out.
4. **`rotate_input` is not fused.** The roofline's "`rotate_input` into `build`" does not fit: the builder is a single CTA, and the rotation needs the builder's row order (prefix scan). Folding it into the gate+up `project` would recompute it per column CTA (36×). It stays a launch (2.0 / 4.1 µs).
5. **Counter allocation on first use** happens inside the first decode step that takes the fused path (one `cudaMalloc` of 232 KiB per device and stream). If that ever coincides with an OOM-pressure window, the pass falls back to the standalone kernels (still exact) and is counted. It is never freed (tracked by meminfo).
