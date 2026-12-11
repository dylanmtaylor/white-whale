<!-- status: record
conclusion: MERGE-with-fixes. Review of feature/expert-row-cost (d18430eb, base d976e898), merged with main 24d4dad2 as review/expert-row-cost-rebased (merge a5c4d2f2, fixes 5b2004d4). Flags off, the 64 existing moe.cu kernels compile to identical SASS (re-verified), and the flags are dispatch-only, read at step boundaries and never captured. O1's per-item body is project_tile_at with no shared memory, no barrier and the same 6 HMMA per k-step, so it is bit-exact by construction; O2a's mark is safe under the single-issuing-thread rule it enforces, and the joint acquire keeps each device's acquire order and adds no host wait; O2b uses a real cooperative launch sized from the occupancy of late_one_pass itself. Two fixes pushed: below one wave WW_EXPERT_FLAT now launches project itself (was a 1-D project_flat with one item per CTA), and the microbench times GPU work only (a hold kernel keeps host launch latency out of the 7 us fixed-cost bar). Open: the O2a GPU test never refills a slot that an earlier pass still reads. CPU tests 633 + 6 + 14 passed; Python 294 run, OK.
link: verify-row-cost-2026-12-11.md
-->
# Review: cheaper verify rows, O1 / O2 (`WW_EXPERT_FLAT`, `WW_FETCH_EARLY`, `WW_FETCH_LATE_ONE`, 2026-12-11)

Independent review of `origin/feature/expert-row-cost` (`d18430eb`, base `d976e898`), diffed against `origin/main`.

- Design under review: [verify-row-cost-2026-12-11.md](verify-row-cost-2026-12-11.md) §4 and §6 "Built".
- Bracket plan: [verify-row-kernel-bracket.md](../../benchmarks/harness/plans/verify-row-kernel-bracket.md), Parts B and C.

**Verdict: MERGE-with-fixes.** All three flags default off. The fixes below are pushed on the rebased branch; the GPU
tests and Part B must pass before any bracket.

## Branches

| Branch | Commit | Content |
|---|---|---|
| `review/expert-row-cost-rebased` | merge `a5c4d2f2` | `origin/main` (`24d4dad2`: `WW_COLD_RESIDENT_FIRST`, `white-whale top`) merged into the feature branch |
| | fixes `5b2004d4` | Findings 1 and 2 |
| `review/expert-row-cost` | branch head | This note, on top of the feature branch (`d18430eb`) |

Merge conflicts and their resolution:
- `src/runtime_flags.rs`: `FLAGS` is now 63 entries (59 + `WW_COLD_RESIDENT_FIRST` + the three new flags).
- `src/runtime_flags/tests.rs`: the reset list carries `COLD_RESIDENT_FIRST`, `FETCH_EARLY` and `FETCH_LATE_ONE`.
- `benchmarks/harness/gen_override.py`: `EXTRA` is the union of both sides; `override.yml` regenerated (unchanged).
- `CONFIGURATION.md`: regenerated (354 flags, 63 switchable); `gen_configuration.py --check` passes.
- `src/moe.rs`, `src/env_registry.rs`, `tools/configuration.toml`, the ledger and the plan merged without conflicts.
  `WW_COLD_RESIDENT_FIRST` acts on prompt groups only and does not meet the decode paths touched here.

## Findings, ranked

| # | Severity | Where | Finding | Status |
|---:|---|---|---|---|
| 1 | Medium | `native/moe.cu` `launch_flat` | With the flag on and the work within one wave, the branch launched `project_flat` on a 1-D grid with one item per CTA, not today's launch | Fixed |
| 2 | Medium | `benchmarks/micro/verify-row-expert-micro.cu` timing loop | The timed gate/up launch includes the host's submission latency, which biases the absolute 7 µs fixed-cost bar | Fixed |
| 3 | Medium (test gap) | `cuda_fetch_early_late_one_match` | The O2a test copies into fresh poisoned slots, so it never refills a slot that an earlier pass still reads: the one hazard O2a introduces | Test added 2026-12-11 (merge to main, compiles; not yet run): runs in the next GPU session |
| 4 | Low | `ds_moe_late_one` | Cooperative launch beside concurrent prompt-lane kernels: no deadlock, but the grid can wait for SMs to drain | Open: Part C guard |
| 5 | Low | `project_flat` SASS | Block indices move from the uniform datapath to per-thread registers (368 → 440 instructions for gate/up), plus two integer divisions per item | Microbench decides |
| 6 | Low | `benchmarks/micro/build.py` | The microbench builds against the branch name `feature/expert-row-cost`, which disappears after the merge | Pin a commit at merge |
| 7 | Low | Plan Part C | O2a and O2b only appear together (X12), and the counter checks are not gates | Open: plan edit |

**1. Below one wave the flat flag changed the launch (fixed).**
- Scenario: `WW_EXPERT_FLAT=1` and a pass of 3 gate/up jobs (1,728 items, below the 2,256 capacity).
- The branch launched `project_flat<<<1728, 128>>>`, a different kernel. It is the same arithmetic, but it has a
  different instruction stream (finding 5) and a 1-D dispatch. The note (§6) and `configuration.toml` promised
  "one CTA per item, as today".
- Fix: `launch_flat` launches `project<…><<<dim3(tiles, jobs, zs)>>>` when `per <= 1` (`flat_loops`). That is the
  flag-off kernel and grid, so this case is byte-identical by construction.
- `expert_flat_launches` now counts looping launches only. The struct comment, the plan's metric table and the
  `configuration.toml` doc are updated to match.
- The microbench's `flat` variant mirrors the rule. `flat_min` keeps the 1-item kernel for comparison.
- Test: `expert_flat_grid_rule` asserts `ds_expert_flat_loops` (the predicate `launch_flat` uses) at the
  boundaries (576, 1,728, 2,256 → stock; 2,257, 2,304, 29,440 → flat; capacity 0 → stock) and equal to `per > 1` for
  1 to 6,768 items.

**2. The microbench measured launch submission (fixed).**
- After each `cudaEventSynchronize` the GPU is idle. `ev[0]` therefore runs at once, and the gate/up kernel starts
  only when the host has submitted it, a few µs later.
- That gap lands in the least-squares intercept (`fixed_us`) for every variant. The verdict compares the flat
  intercept with the absolute 7 µs bar, and "today ~11" comes from nsys kernel durations (GPU time only). A flat
  kernel that meets the bar on GPU time could print FAIL.
- Fix: a `hold` kernel (~80 µs spin) is queued before `ev[0]`, so both timed launches are queued before the start
  event runs.
- Compiled with nvcc 13.5 (`-arch=sm_120f`, no device); not run.

**3. The O2a GPU test does not exercise the hazard (test added, not yet run).**
- The early copy is safe only if every earlier reader of the refilled slot is on the legacy stream before the mark.
  The test uploads into fresh, 0xFF-poisoned slots, so a wrong wait would go unnoticed.
- Add a case: run a pass that reads expert A from slot S, with a `hold` kernel ahead of it so it is still running.
  Then record the mark and copy expert B into S with `ds_fetch_copy_h2d_early`. Assert that the first pass's output
  equals A's reference and the next pass equals B's. Repeat with the mark recorded before the reader is enqueued:
  that is the negative control, which must differ or be flagged by compute-sanitizer racecheck.

**4. Cooperative late pass beside other work (open).**
- `late_one_pass` uses `cg::this_grid().sync()` under `cudaLaunchCooperativeKernel`. The grid is at most the
  occupancy of `late_one_pass` itself (62 registers, 8 per SM: 1,504 CTAs). The widest phase at 2 jobs is down, with
  1,280 items. The driver guarantees co-residency, so it cannot deadlock.
- With prompt-lane prefill kernels on the same SMs (mixed prefill + decode), the launch can wait until enough SMs
  drain. Seven small launches would trickle through instead.
- Under MPS the occupancy query ignores the client's SM share. `cudaErrorCooperativeLaunchTooLarge` would then be a
  hard decode error, not a fallback. MPS is not a production setting.
- Add a mixed prefill + decode guard (`tools/mixed_prefill_decode.py`) on the X12 arm.

**5. `project_flat` codegen (for the microbench to judge).**
- Same 40 registers as `project`, no shared memory, no local memory, and `__launch_bounds__(128, 12)` keeps
  12 CTAs per SM.
- Both have 6 `HMMA` and no FP32 FMA, add or multiply outside them, so the accumulation order is unchanged.
- The per-item `bx`/`by`/`bz` are loop-carried. Address arithmetic that was uniform (`UIADD3`/`UIMAD`) becomes
  per-thread (`IADD`/`IMAD`): gate/up goes from 368 to 440 instructions, down from 352 to 408. Each item also does two
  integer divisions.
- This is cheap against a 2-HMMA-per-k-tile, DRAM-bound body, but the microbench's per-job slope is where it would
  show.

**6.** `build.py` resolves `feature/expert-row-cost` (or `origin/…`). Replace it with the merged commit when the branch
merges, as the other entries pin experiment commits.

**7. Part C gates.** See "Part C gate additions" below.

## Review questions

**O1 correctness.**
- Indices:
  - `flat_item` maps w → (w mod tiles, (w / tiles) mod jobs, w / (tiles·jobs)), the linear block order of
    `project`'s grid.
  - `project_tile_at` reads only `idx.x()`/`idx.y()`/`idx.z()` and `threadIdx`. `ny()` is used only by
    `rotate_input_at` (the paired output offset), where `late_one_pass` passes `nrows`, the stock grid.y.
  - No `gridDim`/`blockIdx` remains in the per-item bodies; the loop strides by `gridDim.x` outside them.
- Per-item state: no `__shared__` and no `__syncthreads` in `project_tile_at` (`cuobjdump -res-usage`: SHARED 0).
  The only early exit is `return false` for a padded job, which ends that item only.
- Accumulation order: per item the fp32 accumulation is inside the same `mma` sequence and split-K boundaries.
  Partials are stored, not accumulated across items.
- Capacity:
  - `cudaOccupancyMaxActiveBlocksPerMultiprocessor` on the actual `project_flat` instantiation at 128 threads and 0
    dynamic shared memory, times `cudaDevAttrMultiProcessorCount`, cached per device. That is 12 × 188 = 2,256.
  - Registers limit it to 12 (40 × 128 = 5,120 per CTA) and so does the 1,536-thread SM limit.
  - If the query fails the capacity is 0, and the path is now the stock launch (finding 1).
- Below capacity: stock launch (finding 1, fixed).

**O2a races.**
- Source: `cold_experts()` pinned host copies, static after boot (only the `SlotFormat::Full && cold_upload_pinned`
  branch takes the early copy). The bytes are final whenever the copy runs.
- Destination: only slots refilled in place (`reuse.is_some()`). Freshly allocated slots keep the fork at the call.
- Readers of the evicted expert:
  - Expert passes and late passes of earlier layers, which the issuing thread enqueued on the same legacy stream
    before the mark. The previous layer's peer collect is also before the mark.
  - This layer's routed experts are stamped and cannot be evicted.
  - Between the mark and the copy the thread enqueues only the router, shared expert, staging, the hop poll, slot-table
    writes and (on the primary in joint mode) nothing else, since builds now follow both acquires.
  - The old fork covered no other stream either, so prompt lanes, the drafter and peer devices are exactly as
    protected as before: by stamps and pins, not stream order.
  - With `WW_HOMES_THREADS=1` or `WW_DECODE_PIPELINE=1` another thread could enqueue a reader after the mark, and
    `fetch_early_allowed` makes the flag inert there. `WW_PREFETCH` is excluded too.
- Stale marks: `marked` is cleared after the acquires and by every join. A stale mark is harmless, because
  `ds_fetch_copy_h2d_early` is reached only from `acquire_side` with `cache.fetch_early` set in the same layer, after a
  fresh mark. A device without a mark (the peer when `parallel` is false) falls back to `ds_fetch_copy_h2d`.
- Acquire order: per device the sequence of `acquire_routed` calls is unchanged (A then B, as before). The builds
  between them touch no cache state: they read `cache.slots` and write descriptors. So LFU stamps, evictions and fills
  match.
- Deadlock: the joint acquire adds only stream waits (`cudaStreamWaitEvent` on a recorded mark), no host wait. Any host
  sync an acquire might do (reclaim) waits on work that is already enqueued. Neither card's acquire depends on the
  other card's build, and passes are launched after both builds in either mode. No cycle.

**O2b correctness.**
- Barrier: `cooperative_groups::this_grid().sync()` under `cudaLaunchCooperativeKernel`. The device attribute is
  checked and the grid is ≤ the kernel's own occupancy × SMs. No early return precedes a barrier; the per-phase loops
  are block-uniform.
- Scratch: same `cache.scratch`, the same stream as the stock late pass (`fetch_split_pass` uses it too) and the same
  layout function (`resident_scratch`). The down input sits after the paired gate/up input. Sized for `nrows`, it fits:
  2·H + I halves per row against 4·I + H.
- Cross-CTA data: `rotated`, `down` and `partial` go through `ld.global.cg` after each barrier. That matters for
  `partial`, which phase 3 reads and phase 4 rewrites, so L1 could hold stale lines. Weights, `x` and the descriptors
  (a `__grid_constant__` parameter, 2,224 B of constant bank) are read-only in the launch.
- Cutoff: the host builder refuses more than 32 rows or more than 2 jobs (`late_one_descriptors`). `ds_moe_late_one`
  re-checks both against `LATE_ONE_JOBS`/`LATE_ONE_ROWS` before the `memcpy` into the fixed-size `Descriptors<32>`,
  and returns `cudaErrorNotSupported` (nothing launched) otherwise. The device side has no separate check, but it
  cannot be reached with larger counts. `late_one_descriptors_match_the_builder` pins the two constants together.
- Fallback: unchanged `fetch_split_build` + `fetch_split_pass` when the flag is off, the descriptors refuse, or the
  native call reports not supported.

**Identity and decode safety.**
- SASS: `native/moe.cu` from the base and the branch, compiled with `nvcc -std=c++17 -O3 -arch=sm_120f -include
  native/release_trace.cuh`. Every function's `cuobjdump -sass` was compared after normalising the anonymous-namespace
  hash: 64 of 64 base kernels are identical, and the branch adds 6 (4 `project_flat`, 2 `late_one_pass`). The fix
  touches host code only.
- `-DDS4_RECIPE_PREFILL` was not set. It guards only host code at `moe.cu:2430`.
- Host dispatch with the flags off: `flat` is false (`expert_flat_on`), `early_marked` is false (no mark, the per-side
  loop is today's order) and `late_one_try` returns at once. Only the acquire/build loop was restructured into closures
  (same calls, same order).
- Read points: the native cell and the two Rust cells are written by `/admin/flags` between scheduler steps (the
  flags are not `idle_only`). The flat flag is read per pass and the fetch flags per layer, so a step sees one value.
- Graphs: expert passes are never captured. `acquire` refuses inside a recording (`moe.rs` "expert acquire inside a
  decode graph recording"), `WW_DECODE_GRAPH=1` captures the FFN entry only, and `graph_run` passes `flat = false`. A
  runtime flip therefore cannot leave a stale captured expert kernel.

**Microbench validity.**
- Footprint: it `#include`s `moe.cu`, so the kernels are the engine's own instantiations (same registers, same
  `__launch_bounds__`). The occupancy is queried on the same kernels.
- Expert distribution:
  - Each launch streams experts from DRAM: 64 rotating copies against an L2 of about 9 experts.
  - Job counts per verify-row size come from the note's (240 + 113·rows) / 86 fit, which is the per-card form of the
    ~116 new (layer, expert) per row.
  - The sweep's 1/1/2/3 rows per job match the nsys mix.
  - Not modelled: rows beyond ~20 jobs per launch in the sweep (max 30). The 25k C6 case (~46 jobs) is only in the
    Part C guard.
- Bar: today 5.8 (gate/up) + 2.95 (down) ≈ 8.75 µs per job. 8.75 − 8.05 = 0.70 µs × ~58 jobs per GPU per row (289.4
  jobs / 5 rows) ≈ 0.04 ms per row, the O1 share (0.03–0.05) of the 0.076 ms kernel-efficiency gap. The fixed term
  11 → 7 µs per layer × 40 MoE layers ≈ 0.16 ms per step is the "base" column. The derivation is consistent.
- Timing: fixed (finding 2).

**Tests.**
- CPU, meaningful:
  - `expert_flat_grid_rule` checks the native arithmetic through FFI, not a Rust copy: bijection, rounds and tail, now
    the dispatch predicate too.
  - `late_one_descriptors_match_the_builder` checks against the builder model over random routes, parities and both
    layouts, and pins the native limits.
  - The runtime-flag test checks parse, read and reset.
- GPU tests: the identity tests poison outputs and compare words, padded and fitted grids, `fused` 1 and 2. Gap:
  finding 3.

## Test results (rebased branch, CPU only)

| Suite | Result |
|---|---|
| `cargo test --release --locked --features recipe-prefill,flashinfer-prefill` | 633 passed, 113 ignored (main crate); 6 passed (engine_top); 14 passed, 1 ignored (hop_fusion_stage0); 0 failed |
| `python3 -m unittest discover -s tests -p 'test_*.py'` | 294 run, OK (5 skipped) |
| `tools/gen_configuration.py --check` | OK |
| Microbench, `nvcc -arch=sm_120f` (fixed source, worktree `native/`) | compiles; not run (no GPU) |

## GPU test order (session agent, both inference GPUs free; stop production first, see docs/testing.md)

1. Stock paths through the refactored device functions (flags off):
   - `env -u SHELLOPTS bash tools/test_gpu.sh cuda_expert_grid_fit_matches -- --nocapture`
   - `env -u SHELLOPTS bash tools/test_gpu.sh cuda_fetch_split_matches_single_pass -- --nocapture`
   - `env -u SHELLOPTS bash tools/test_gpu.sh cuda_expert_epilogue_fuse_matches -- --nocapture`
2. O1 identity: `env -u SHELLOPTS bash tools/test_gpu.sh cuda_expert_flat_matches -- --nocapture`. Expect
   "bit-identical" on every line and more than 0 flat launches (the 36- and 48-token passes loop).
3. O2 identity: `env -u SHELLOPTS bash tools/test_gpu.sh cuda_fetch_early_late_one_match -- --nocapture`. It now
   includes the finding-3 refill race (both lines must print, the negative control with pass 1 != A).
4. O2b under racecheck, once: `compute-sanitizer --tool racecheck` (or `synccheck`) on the test binary with filter
   `cuda_fetch_early_late_one_match`. This covers the grid barrier and the `.cg` loads.
5. Part B microbench (`benchmarks/micro/build.py verify-row-expert-micro`, after pinning finding 6), one card.
   Identity must be "yes", then the verdict.

## Part C gate additions

The plan's gates stay: the fixed-chain slope at `cap:2`/`cap:7` under C and X12, planning T = 1 on two seeds with A/B/A
brackets, the C1 404k step ±0.1 ms, the C6 404k loss ≤ 0.5 ms (`forward_ms`), the 25k C6 band, fills per step ≤ 1.05×
the control, identity hashes and Xid. Add:

| Gate | Pass |
|---|---|
| O2a in effect | `fetch_early_copies / expert_cache.misses` ≥ 0.9 on the X12 arm (otherwise the arm did not test O2a) |
| O2b in effect | `fetch_late_one_passes / (passes + fallbacks)` reported; with no one-launch passes, O2b is untested and has no verdict |
| O2 attribution | X12 vs X1 is the O2 delta (a+b). If O2 passes, one X1 + `WW_FETCH_EARLY=1` arm at seed 1000 splits a from b |
| Mixed prefill + decode (finding 4) | `tools/mixed_prefill_decode.py` on X12 vs C: decode step within the C–C band, no fatal line, no watchdog |
| `expert_flat_launches` | > 0 on X1 / X12 at 25k C6 (the widest case loops); 0 is expected only where every pass fits one wave |
