<!-- status: promoted
conclusion: `expand_prepare` load hoisting (`WW_EXPAND_PREPARE_V2`); live.
link: ../../benchmarks/reports/r75-kernel-levers-20261207.md
-->
# `expand_prepare` / `prepare` load hoisting (`WW_EXPAND_PREPARE_V2`, 2026-12-07)

CPU-only build and SASS analysis; no GPU, container or harness was touched. Branch `experiment/expand-prepare-hoist` from `main` with `docs/kernel-roofline-r73` merged. Item #4 of the [kernel roofline study](kernel-roofline-r73-2026-12-07.md) (§2 rank 4, §4.2).

## 1. What it fixes

`expand_prepare` (the fused residual expand of one branch + RMS prepare of the next, `native/residual.cu:234`) takes 13–15.5 µs per launch whatever the row count (4 to 37 rows): 1.17 ms per C6 step and 1.05 ms per C1 step on the critical path (study table #11). One 256-thread CTA per row, 20 elements per thread.

The SASS of the production decode kernel `expand_prepare<true, float, float>` (sm_120f, today's `main`) shows why: only 10 of its 121 global loads are issued before the first global store. Every iteration of the expand loop stores the four new streams to `h`, and the compiler must assume a store to `h` may alias the next iteration's `x` load (no `__restrict__`), so the next load waits for the store, one full load latency per iteration. The output loop has the same pattern with the `norm` load against the `out`/`remote` stores. That is **~40 serialized load round trips per thread** (20 + 20), about 0.35 µs each, which matches the flat 13–15 µs.

The mix-updating `prepare<true, …>` (`native/residual.cu:103`; layers 0 and 20, after an Engram apply, every non-fused prepare) has the second half of the problem: its 80 stream loads are batched, but its output loop does 20 `norm` load → `out` store round trips.

## 2. Row reduction: no split across CTAs

Both kernels reduce over the row: `h_inv` is the inverse RMS of the 4 × 5,120 new stream values and `collapsed_inv` the inverse RMS of the 5,120 collapsed values. With `WW_FAST_RMS=1` (production) each is a per-thread sum in `j` order, a `__shfl_down` warp tree, and a serial sum of the 8 warp partials by thread 0; with `0` a serial `add_squares` over shared memory in feature order. Splitting a row over 2–4 CTAs would change that order (not bit-exact) unless a two-phase scheme reproduces it exactly. **One CTA per row is kept**; only the load schedule changes.

## 3. Mechanism

`WW_EXPAND_PREPARE_V2=1` selects two new kernels; with the flag unset the old kernels run, and their SASS is byte-identical to `main` (§6).

- **`expand_prepare_v2`** (`native/residual.cu:378`): every pointer parameter is `__restrict__`, and the body (`expand_prepare_body<…, V2 = true>`) loads the row's `x` (20 values), the four old streams (80) and the `norm` weights (20) into registers **before** the `mix` → shared-memory copy and its barrier, so all loads are in flight together. The expand loop then reads the registers, and the output loop multiplies by the preloaded weight. Each value, each `__fadd_rn` / `__fmul_rn`, and their order is unchanged; `fresh`, the energies and the output are computed exactly as in v1.
- **`prepare_v2`** (`native/residual.cu:213`): `__restrict__` pointers, and the 20 `norm` weights are loaded at kernel entry, so the output loop does stores only.
- The v1 kernels are now thin wrappers around the same bodies with `V2 = false` (`native/residual.cu:202`, `:367`); the `if constexpr (V2)` branches vanish and the generated code is identical to `main`.
- **Dispatch** (`native/residual.cu:460`–`:557`): `ds_hc_v2_parse` (exactly `"1"` is on; unset, empty, `0`, `11`, `" 1"`, `true` are off), read once per process by `ds_hc_expand_prepare_v2_enabled`. `expand_prepare_kernel` / `prepare_kernel` pick the kernel; every launch goes through them, including the BF16 prompt entries and the `WW_DEFER_FINISH` slice loop. `ds_hc_expand_prepare_variant` / `ds_hc_prepare_variant` take the variant explicitly; the production entries (`ds_hc_expand_prepare_to`, `ds_hc_prepare_to`, `ds_hc_prepare_b_to`, `ds_hc_expand_prepare_b_to`) pass the process flag. `ds_hc_final` (the readout `prepare<false, …>`, once per step) is unchanged.
- Launch shapes, streams, arguments and buffers are unchanged, so the decode graphs, the HC side stream, the arena v2 audit and the hop direct-staging `remote` store are unaffected (no allow-list entry needed: no buffer, stream or lifetime changes).

## 4. Aliasing argument per call site

`__restrict__` is a promise that, during the kernel, no element is accessed through two different parameters when one of the accesses is a write. In-place access through **one** pointer is allowed: `h` in `expand_prepare` (each element read and rewritten by the same thread) and `mix` in `prepare` (`mix[0..3]` read by every thread before a barrier, rewritten by `update_mix` after it; `mix` is written, so it stays a plain coherent load, not `.nc`).

The production chain has a single FFI caller per kernel family. For `expand_prepare` it is `residual::expand_prepare_to` (`src/residual.rs:640` BF16, `:654` FP32); for `prepare` it is `residual::prepare_to` (`src/residual.rs:394`, `:408`). In both, the written buffers are allocated inside the function:
- `input = rt.buffer(batch * DIM)` at `src/residual.rs:390` (prepare) and `:635` (expand_prepare);
- `h_inv = rt.buffer(batch)` at `:636`;
- `projection` comes from `projection()` at `:379`.

None of these can overlap a live `Dev`.

| Call site | `h` | `x` / `y` | `mix` | `projection` | `norm` | `out` / `h_inv` | `remote` | Overlap? |
|---|---|---|---|---|---|---|---|---|
| `src/batch.rs:933`, FFN entry of a fused decode layer, through `expand_prepare_to` | `&mut h`, the step streams | `&y`, the attention output (a different `Dev`) | `&mut mix`, read-only here | — | weight `vector_ptr` (`src/residual.rs:634`) | fresh (`:635`, `:636`) | `moe::staging_x_target` (`src/moe.rs:7139`): the **peer device's** boot-time staging landing (`hop::staging_x_target`, `src/hop.rs:480`), or null | No |
| `src/batch.rs:1012`, next layer's attention entry, through `expand_prepare` | same | `&y`, the MoE output | same | — | weight | fresh | null | No |
| `src/decode_graph.rs:1108` (`eager_entry`) and `src/moe.rs:6488` (`graph_ffn_segment`) | `borrow_dev(ah)` | `borrow_dev(arena_y)` (`src/decode_graph.rs:1190`, `:1201`) or the `graph_tail` output (`:1321`) | `borrow_dev(am)` | — | weight | fresh (arena slice) | null | No. `ah`, `am` and `y` are disjoint regions of one arena (`arena_layout`, `src/decode_graph.rs:510`; offsets at `:657`) |
| `prepare_to` callers: `src/batch.rs:331`, `:379`, `:412`, `:600`, `:611`, `:628`, `:684`, `:835`, `:971` (`remote` = staging landing), `src/draft.rs:134`, `:153`, `src/decode_graph.rs:1111`, `src/moe.rs:6491` | `&h` | — | `&mut mix`, a distinct `Dev` (e.g. `h_a` / `mix_a` are separate `Option`s at `src/batch.rs:599`) | fresh (`src/residual.rs:379`) | weight | fresh (`:390`) | landing or null | No |
| `WW_DEFER_FINISH` slices (`native/residual.cu:855`) | row offset `a` of the same `h` | same offset of `x` | same offset | — | weight | same offset of `out` / `h_inv` | `remote + a·width` or null | No: each slice is a row range of the same disjoint buffers |
| Tests: `src/residual.rs:928` (`ds_hc_prepare_to`), `:1155`, `src/moe.rs:9404`, `tests/moe_pressure.cu:906`, new `cuda_expand_prepare_v2_matches_v1` | separate `cudaMalloc`s / vectors | separate | separate | separate | separate | separate | landing + offset or a separate buffer | No |

No call site passes the same buffer, or overlapping ranges, as an input and an output. Rust's borrow rules guarantee `&mut h` / `&y` and `&h` / `&mut mix` are different `Dev`s. Pool and arena allocations are disjoint while live, and the only borrowed views used here are the disjoint arena regions above. So `__restrict__` is valid on every call, and no unrestricted instantiation is needed.

Two further assumptions, both kept:
1. **`.nc` loads.** `expand_prepare_v2`'s `x`, `mix` and `norm`, and `prepare_v2`'s `h`, `projection`, `scale`, `base` and `norm` are `const __restrict__`, so the compiler may use `LDG.E.CONSTANT` for them (PTX: 41 `ld.global.nc` in `expand_prepare_v2`, 106 in `prepare_v2`, i.e. the 80 stream loads too), which requires them to be read-only for the life of the kernel. They are: their producers (MoE finish or deferred slices, attention, `expand`/`expand_prepare`/Engram apply for `h`, `mix_update` including the HC side stream) are ordered before the launch on the same stream, or joined (`hc_join`, the first statement of `prepare_to` / `expand_prepare_to`) before it. The side stream begins with an event recorded on the legacy stream after the launch, so it never overlaps the kernel. Any agent writing these buffers during the kernel would already be a data race for v1.
2. **`remote`.** The peer's landing is written only by this kernel during its run; the peer reads it after the signal, as before.

## 5. Exactness

Per element, v2 executes the same FP32 operations, with the same intrinsics (`__fadd_rn`, `__fmul_rn`, BF16 RN), in the same order, on the same values. Only the time at which global loads are issued changes. Because nothing aliases (§4), every load returns the same value in v1 and v2. Reductions are untouched (§2). Outputs are bit-identical by construction:
- the new streams `h`;
- the next-branch input `out` and its `remote` copy;
- `h_inv`;
- for `prepare`, the updated `mix`.

The ignored GPU test (§7) checks this bit for bit.

## 6. SASS before / after (sm_120f, `-O3`, the cargo-built `residual.o`)

Measured with `cuobjdump -sass` / `-res-usage`. Columns:
- **Instr:** non-NOP instructions;
- **LDG before 1st STG:** global loads issued before the first global store;
- **Load waves:** groups of global loads separated by stores on the executed path (each one a load latency the thread waits for before it can go on);
- **Output loop:** load/store pattern of the final loop.

| Kernel (production use) | Instr | Regs | LDG total | LDG before 1st STG | Load waves (approx.) | Output loop | Spills (stack / local / LDL+STL) |
|---|---:|---:|---:|---:|---:|---|---|
| `expand_prepare<true, f32, f32>` v1 (decode, `WW_FAST_RMS=1`) | 2,213 | 96 | 141 | 10 | ~40 (20 expand iterations + 20 output) | `LDG → STG` × 20 | 0 / 0 / 0 |
| `expand_prepare_v2<true, f32, f32>` | **2,184** | **128** | 121 | **101** (the other 20 are independent `.CONSTANT` loads issued amid the first stores) | **2–3** | stores only (61) | **0 / 0 / 0** |
| `expand_prepare<false, f32, f32>` v1 | 2,331 | 96 | 141 | 11 | ~40 | `LDG → STG` × 20 | 0 |
| `expand_prepare_v2<false, f32, f32>` | 2,303 | 128 | 121 | **121** (all) | 1–2 | stores only | 0 |
| `expand_prepare<true, bf16, f32>` v1 (prompt) | 2,441 | 96 | 141 | 10 | ~40 | `LDG → STG` × 20 | 0 |
| `expand_prepare_v2<true, bf16, f32>` | 2,369 | 126 | 121 | 101 | 2–3 | stores only | 0 |
| `expand_prepare<true, bf16, bf16>` v1 (prompt, `WW_Y_BF16`) | 2,460 | 96 | 141 | 10 | ~40 | `LDG → STG` × 20 | 0 |
| `expand_prepare_v2<true, bf16, bf16>` | 2,394 | 127 | 121 | 101 | 2–3 | stores only | 0 |
| `prepare<true, true, f32>` v1 (decode prepare) | 1,931 | 48 | 130 | 87 | ~21 (one batch + 20 output) | `LDG → STG` × 20 | 0 |
| `prepare_v2<true, true, f32>` | **1,901** | **80** | 110 | **107** | **1–2** | stores only (61) | **0** |
| `prepare<true, false, f32>` v1 | 2,021 | 56 | 130 | 87 | ~24 | `LDG → STG` × 20 | 0 |
| `prepare_v2<true, false, f32>` | 1,994 | 80 | 110 | 107 | 4 (one per channel barrier) | stores only | 0 |
| `prepare<true, *, bf16>` v1 / v2 | 2,011–2,101 / 1,981–2,083 | 48–56 / 78–79 | 130 / 110 | 87 / 107 | as FP32 | as FP32 | 0 |

**Load/store sequences.** `L` = a run of global loads, `S` = a run of global stores, `B` = barriers.
- Production `expand_prepare` v1: `L1 B1 L9 S4 (L5 S4)×18 L1 S4 B2 (S1 L1)×20 …`.
- v2: `L81 B1 L20 S9 L20 S71 B2 S61`.
- `prepare<true,true>` v1: `L84 B2 L3 S1 L3 (S1 L1)×20 …`.
- v2: `L104 B2 L3 S1 L3 S61`. The `L3 S1 L3` is `update_mix`: projection/scale/base loads by 24 threads, unchanged.

The v1 load counts include a duplicated output loop: the compiler versions the `remote` / no-`remote` paths, and only one of them runs. v2 has 20 fewer loads because both versions share the preloaded weights.

**Registers.** They go up to 126–128 (from 96) and 78–80 (from 48–56), with no spills. At 256 threads per CTA, 128 registers still allow 2 CTAs per SM. The grids are 1–128 CTAs on 188 SMs, so occupancy does not matter.

**v1 is unchanged.** All 25 kernels of `residual.o` other than the new `_v2` ones are byte-identical to `main`'s, including every v1 `expand_prepare` / `prepare` instantiation (instruction-by-instruction `cuobjdump -sass` comparison after stripping the anonymous-namespace hash).

## 7. Tests (CPU only)

- `CUDA_VISIBLE_DEVICES= cargo test --release --locked --features recipe-prefill,flashinfer-prefill`, run with `CARGO_TARGET_DIR=/tmp/ds4-expand-prepare-target`, `CUDA_HOME=/usr/local/cuda` and `WW_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff`: **283 passed, 80 ignored** (main binary); 10 passed, 1 ignored (`hop_fusion_stage0`). New:
  - `expand_prepare_v2_flag_and_kernel_table` (`src/residual.rs`), which covers the host-side dispatch:
    - the parse accepts only an exact `"1"`;
    - each of the 2 × (6 `expand_prepare` + 4 `prepare`) (variant, ParallelRms, stream type, branch-output type) combinations maps to its own non-null kernel;
    - FP32 streams with a BF16 branch output map to null.
  - `cuda_expand_prepare_v2_matches_v1` (ignored, GPU): see §8.
- `env -u SHELLOPTS bash tests/run_moe_pressure.sh <target>/release/build/ds4-flash-rs/<hash>/out/libds4.a`: all cases pass, including a new run of `hop-staging-direct` with `WW_EXPAND_PREPARE_V2=1` (`tests/run_moe_pressure.sh:30`). In that run the FFN-input producer with `remote` = the peer landing goes through the v2 dispatch: still one launch on the owner's legacy stream, the same landing pointers, the same direct-staging protocol.
- Secrets: `git diff main | grep -n 'sk-'` finds nothing.

## 8. GPU commands (GPU owner)

1. **Identity.** No server running, one inference GPU:
   ```sh
   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 CUDA_HOME=/usr/local/cuda \
     WW_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff \
     cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
     cuda_expand_prepare_v2_matches_v1 -- --ignored --nocapture
   ```
   - **Cases:** rows 1 / 6 / 36 / 48 / 128 × ParallelRms 0 / 1. For `expand_prepare`, the stream / branch-output types FP32/FP32, BF16/FP32 and BF16/BF16; for `prepare`, FP32 and BF16 streams. Each case runs with `remote` null and with a separate buffer.
   - **Compared bit for bit, v1 against v2:** the new streams, the next-branch input, `h_inv`, the updated `mix` (prepare) and the whole remote buffer.
   - **Also checked:**
     - with a target, `remote` equals the input;
     - without one, it keeps its canary;
     - the 3 spare rows past the batch keep their canary;
     - `out` and `h_inv` are refilled with the canary before every run (v1 and v2), every batch row is written and the rows past the batch keep the canary.
   - **Expected output:** `expand_prepare v2 identity: 100 cases bit-identical`. Stop if it fails.
2. **A/B: C / X / C**, one boot per arm, in one session, at 600 W. Use a fresh prefix tier and production.env + `WW_STEP_TIMING=1 WW_MOE_STATS=0`. Respect the 2-sample cap: two measured waves or rounds per workload, no more.
   - C = production r73, on an image built from this branch with the flag unset;
   - X = C + `WW_EXPAND_PREPARE_V2=1` (override.yml passes the bare key);
   - C again.

   Per boot:
   - prime;
   - C6 404k: `tools/long_decode.py --clients 6 --output 768 --rounds 2`;
   - C1 404k: `tools/long_decode.py --clients 1 --output 768 --rounds 2`;
   - 25k: `tools/edit_scaling.py --clients 6 --waves 2 --vary 7`.
3. **Gates:**
   - `rows[*].sha256` identical in every arm and workload;
   - no Xid, core or fatal line, watchdog silent; fills ≤ 1.05×;
   - C1 step ≤ min(C, C′) − 0.4 ms (study expectation −0.7 untraced);
   - C6 `forward_ms` −0.5 or better (quote the ±8 % band for C6 tok/s);
   - 25k within the C–C′ band;
   - nothing else on the path worse by > 0.2 ms (C6) / 0.05 ms (C1).
4. **nsys gate.** One light capture of X (`WW_NVTX=1`, the r73 `nsys-light.yml`, 6 s C6 + 2.5 s C1). Steps:
   1. `nsys_phase_shapes.py <sqlite> expand_prepare,expand_prepare_v2,prepare,prepare_v2` (µs per launch at 10 and 37 rows);
   2. `nsys_idle_ledger.py <sqlite> --layers --pairs --json ledger.json` → `nsys_path_families.py ledger.json`. The families now count `expand_prepare_v2` / `prepare_v2` with their v1 kernels; `nsys_families.py` and `nsys_hc_tail.py` match the new names too.

   Gate: **`expand_prepare` µs per launch on the path 13–15.5 → ≤ 8** (the study's estimate is 3–5). The family drops 1.17 → ≤ 0.6 ms (C6) and 1.05 → ≤ 0.55 ms (C1); the study's stretch target is ≤ 0.35 / ≤ 0.3. Also expect the residual `prepare` (`owner attn` / `owner moe_entry` phases) to be down a few µs per launch.
5. **Promotion** follows the keep-gains rule:
   - production.env gets `WW_EXPAND_PREPARE_V2=1`, `gen_override.py` (EXTRA → production key), override.yml, profile, `engine.md`, the `~/llm` template + `sync` ×2;
   - then flip the default in `ds_hc_expand_prepare_v2_enabled`. The change is a pure codegen/load-schedule change, so it is identical by construction; the identity test and the sha256 gate are the evidence.

## 9. REVIEW-CHECKLIST (self-audit)

**Default path**
- [x] Flag unset: `ds_hc_expand_prepare_v2_enabled()` is 0. The kernel tables return the v1 instantiations, whose SASS is byte-identical to `main` (§6). Same grid, block, stream and arguments.
- [x] Parse: only exact `"1"`, unit-tested (`src/residual.rs`, `expand_prepare_v2_flag_and_kernel_table`).
- [x] Every former `<<<>>>` of `expand_prepare` / `prepare<true, …>` now goes through the selection functions, including the BF16 entries and the deferred-finish slice loop (`native/residual.cu:855`). The deferred flush still precedes the y16 launch.

**Exactness**
- [x] No row reduction is split (§2). Per-element op sequence unchanged; only the load timing moves (§3, §5).
- [x] `__restrict__` valid at every call site (§4 table); in-place `h` (expand_prepare) and `mix` (prepare) go through a single pointer.
- [x] `.nc` loads only on buffers that are read-only for the kernel's lifetime (§4).
- [x] Identity test covers both kernels, both ParallelRms, all three type pairs, `remote` null and non-null, rows 1–128, plus canaries.

**Resources**
- [x] 0 spills, 0 stack, 0 local memory in every v2 instantiation (§6); registers ≤ 128.

**Scope / interactions**
- [x] Decode graphs: same launches, captured through the same stream (function-pointer launch, same stub).
- [x] HC side stream, arena v2, hop direct staging: no change in buffers, streams or lifetimes; mock `hop-staging-direct` passes with the flag on.
- [x] `ds_hc_final` (readout, `prepare<false, …>`) untouched.

**Tooling**
- [x] `gen_override.py` EXTRA has the bare `WW_EXPAND_PREPARE_V2`; override.yml regenerated (one line).
- [x] The nsys family scripts map the `_v2` names.
- [x] `docs/engine.md` row.

## 10. Doubts

1. **Registers.** 96 → 128 keeps occupancy at 2 CTAs per SM, irrelevant at these grid sizes. If the GPU shows a ptxas-scheduled stall I did not foresee, a 10 + 10 half preload is the fallback. It would need a re-check of the "stores only" output loop.
2. **No GPU numbers yet.** The 3–5 µs estimate assumes the remaining time is ~3 load waves plus 3–4 barriers and the 8-term serial warp combine. If the kernel lands at 6–8 µs, the next bound is the serial `tid == 0` combine and the barriers, not loads.
3. **The `ParallelRms = 0` path** (`WW_FAST_RMS=0`) keeps its serial `add_squares` over 5,120 values per channel, executed by one thread, which dominates that variant whatever the loads do. Production uses `1`.
4. **`.nc` on `x`.** If a future change lets another stream or the peer write the branch output while `expand_prepare` runs (e.g. a collect that lands into `y` without a stream join), `const __restrict__` on `x` would become wrong. Today every producer is stream-ordered or joined before the launch (§4).
