<!-- status: record
conclusion: MERGE-with-fixes. Review of the WW_PDL lean rework (feature/pdl-lean 924e498a: two instantiations per converted kernel, picked at launch), merged with origin/main 34713c6c as review/pdl-lean-rebased (merge 7f5d7d6f, CONFIGURATION.md regenerated; fix a9ff8c8f). Arming is read once per decode step on the inference thread; every PDL instantiation begins with its wait (static check plus SASS: ACQBULK before the first load), so a PDL kernel after a plain producer is still ordered. SASS claim reproduced against 34713c6c: 106 / 106 plain instantiations byte-identical incl. resource usage, 190 other functions identical. One fix (F1): the per-site preload mask was set by the first kernel a runtime selector returned, so after a WW_EXPAND_PREPARE_V2 flip with WW_PDL=0 and then WW_PDL=1 the other variant's PDL instantiation loaded first inside an armed step; the preload is now keyed by the selected kernel (4 slots per site) with a CPU test. nvcc only (all six TUs plus pdl.cu; sass_diff 402 functions unchanged by the fix); cargo not run (session S held the GPUs). mix_update +355: the trailing trigger stops nvcc from exiting the idle warp early, so the 10 shuffle groups get divergence guards; without the trigger (or with it right after the wait) the PDL instantiation is as long as the plain one. Runtime cost is small; no change needed before L3. Plan: L1's three-arm loop exceeds the 10-minute command rule; run each arm as its own background job.
link: pdl-decode-2026-12-12.md
-->
# Review: `WW_PDL` lean flag-off path (`feature/pdl-lean`), 2026-12-13

This is an independent CPU-only review of the lean rework for whoever runs [plan "Lean build (session S)"](../../benchmarks/harness/plans/pdl-decode.md#lean-build-session-s) or merges the branch. Design: [note §9](pdl-decode-2026-12-12.md#9-lean-flag-off-path-2026-12-12). Reviewed: `924e498a` against its PDL parent `ef1e6dfc` (what changed since `review/pdl-decode-probe` `3fb85353`), and the merge `ef1e6dfc`.

## 1. Verdict and branches

**MERGE-with-fixes.** One fix is pushed. Nothing here blocks the GPU session. Run the CPU tests on the fix before building the image.

| Branch | Commit | Content |
|---|---|---|
| `feature/pdl-lean` | `924e498a` | reviewed |
| `review/pdl-lean-rebased` | `7f5d7d6f` | merge of `origin/main` `34713c6c` (own-output r5). The only conflict was `CONFIGURATION.md` line-number drift, regenerated with `tools/gen_configuration.py` (76 switchable flags). `gen_notes_index`, `check_links` and `check_names` pass |
| `review/pdl-lean-rebased` | `a9ff8c8f` | fix F1 + CPU test |
| `review/pdl-lean` | this note | on `a9ff8c8f` |

**Compiled:**

- **nvcc:** all six TUs that include `pdl.cuh`, plus `pdl.cu` (plain, and `residual.cu` with `-DWW_PDL_CHECK`).
- **`tools/sass_diff.py --base HEAD` on the fix:** 402 functions identical, so F1 is host-only.
- **cargo:** not run, because `white-whale-bench` (session S) held the GPUs throughout.

## 2. Findings

| # | Severity | Where | Finding | Status |
|---|---|---|---|---|
| F1 | HIGH under the review rubric (any path to a first load inside an armed step); needs two runtime flips | `native/pdl.cuh` `ww_pdl_preload` (was: one `loaded` mask per call site) | Explained below the table | fixed `a9ff8c8f` |
| F2 | low | `native/residual.cu:403` `mix_update` | +355 instructions in the PDL instantiation. Cause and cost in §5 | fixed 2026-12-13 (option 2, `a8e0821d`: +2) |
| F3 | low | `ww_pdl_preload` | Explained below the table | open (L1 measures it) |
| F4 | note | pre-existing on `main` | Explained below the table | record |

**F1: the preload mask was per call site, not per kernel.**

- **What the old code did:** the mask is filled by the kernel `pick(true_type)` returns on the site's first run. Four sites pick at runtime: `residual.cu:523/573/576` through `expand_prepare_kernel` / `prepare_kernel(v2, parallel_rms)`. `WW_EXPAND_PREPARE_V2` is runtime-switchable (not idle-only); `parallel_rms` is fixed per boot (`fast_rms()`). The other variant's PDL instantiation was never preloaded.
- **Failing sequence:**
  1. Boot with `WW_PDL=0` and `V2=1`.
  2. Flip `V2=0`. The plain v1 kernel loads (as on `main`).
  3. Flip `WW_PDL=1`. The first armed step's `ww_launch` picks `expand_prepare<..., true>`, which has never been loaded, so it loads lazily mid-step while a hop poller may be spinning.
- **Fix:** each site keeps up to 4 slots keyed by the PDL kernel pointer (more kernels than slots: loaded every time). This adds one selector evaluation and one or two relaxed loads per launch.

**F3: the "loaded on every device" test compares against all visible devices.** A site that only runs on a subset of the visible devices keeps calling `cudaGetDevice` and testing one bit on every launch. With more than two visible devices, such as a bare-metal run that sees the RTX 5080, every site does this. It is host overhead only, in the tens of ns per launch. The production container sees two GPUs, and the converted sites run on both.

**F4: a runtime flip of any kernel-selecting flag lazily loads the newly selected plain kernel inside a decode step, on `main` too.** Examples are `WW_EXPAND_PREPARE_V2` and route-topk v2. F1 removes only the PDL-specific delta: with `WW_PDL=1` already on, the flipped variant's PDL kernel is still first loaded in the step after the flip, exactly like its plain kernel on `main`. Fixing the class would take one of these:

- `CUDA_MODULE_LOADING=EAGER`, which costs boot time and memory, so measure it first.
- A preload of both variants in the flag's setter.

Not PDL's to fix.

## 3. Arming semantics (item 1)

- **Read once per step.** `src/model.rs:3784` arms before `forward_batch` and drops the guard right after it, so the drafter, the sampling tail and prompt chunks stay outside. `pdl::arm()` reads the runtime cell or the boot value once. The `ds_pdl_armed` thread-local is the only value `ww_launch` reads. The guard is a `Drop`, so it disarms on the error and unwind paths too.
- **Mixed within a step:** an armed step still launches plain on:
  - prompt lanes (`ds_prompt_lane >= 0`);
  - any stream other than `ds_stream()`;
  - other threads (the arm is thread-local);
  - unconverted kernels;
  - the driver-refused fallback.

  All of these are full stream dependencies.
- **PDL kernel after a plain producer:** the `Pdl = true` instantiation always begins with `griddepcontrol.wait`:
  - The static check requires `ww_pdl_wait<Pdl>();` as the first statement of every kernel named in a `WW_PDL_KERNEL` site, selector targets included. It also requires `Pdl` as the last template argument inside sites and selectors, and `false` everywhere else.
  - SASS spot check: `mix_update<true>` has `ACQBULK` at `0x40`, before its first `LDG`.

  The wait returns at once when the predecessor already finished or never triggered, so this ordering is safe.
- **Plain kernel after a PDL kernel:** it is launched without the attribute, so it gets full serialization. Mixing is safe in both directions.

## 4. Lazy-load preload (item 2)

**What it is.** `cudaFuncGetAttributes` on the PDL function, which is the documented way to force a lazy load without launching. No zero-work launch is involved.

**When each kernel gets loaded:**

- **Converted call sites:** every `ww_launch` calls the preload whether or not the step is armed, the first time the site runs on a device, next to the plain kernel's own first launch. Since F1, this also covers each kernel a selector yields.
- **Hop kernels:** the canary (`native/hop.cu`) loads all four `<true>` hop kernels on both devices (`cudaSetDevice(g->dev[c].device)` inside the loop), with `HOP_TRY`, before `cudaDeviceSynchronize`.
- **Runtime flip 0 to 1:** the flip path needs no work of its own. Every site that ran before the flip, armed or not, has already loaded its PDL kernel on that device.

**Remaining exposure.** A site, or a selector branch, whose very first execution on a device falls inside an armed step. That is the same moment its plain kernel would first load on `main` (F4), so it is not new.

**Cost:**

- One-time: one function load per PDL instantiation per device (106 instantiations × 2 devices at most), spread over warm-up.
- Steady state, before F1: one relaxed load and a compare per launch.
- Steady state, after F1: plus one selector evaluation and a short slot scan.

## 5. SASS identity (item 3) and `mix_update` (item 5)

**Methodology** (`tools/sass_diff.py`):

- **Flags:** nvcc flags equal build.rs for the six TUs: `-std=c++17 -O3 -arch=sm_120f -Xcompiler -fPIC -include native/release_trace.cuh`, the recipe flags for `moe.cu`, and `-DDS4_FLASHINFER_PREFILL` for `attention.cu`. `flash_flags` apply only to `flash_mla.cu`, which includes no PDL header. `-DWW_PDL_CHECK` is never passed.
- **Comparison:** each function's full `cuobjdump -sass` instruction and encoding lines. Addresses are kept, which is stricter than stripping them. Only the name line is dropped. `-res-usage` (REG, STACK, SHARED, LOCAL, constant banks) is appended to each function.
- **Coverage gap:** host code is not covered. The flag-off host cost (`ww_launch`'s preload and selection) is what L1 measures.

**Reproduced** against `origin/main` `34713c6c` on `a9ff8c8f`: 26 / 26 definitions, 106 / 106 plain instantiations identical, 190 other functions identical. The PDL deltas match note §9's table.

**Own spot check:** separate nvcc builds of `residual.cu` and `hop.cu` from `origin/main` and from `HEAD`.

| Kernel | SASS lines (with encodings) |
|---|---|
| `mix_update<false>` | equal to main's `mix_update` (1232 lines) |
| `hop_poll_kernel<false>` | equal to main |
| `hop_push_kernel<false>` | equal to main |
| `mix_update<true>` | 1936 lines |

**`mix_update` +355: the cause is the trailing `ww_pdl_trigger<Pdl>()`.**

- **In the plain kernel:** nvcc exits threads outside the `tid 32..47` warp early (`@P0 EXIT`), so the warp that does the 20-round `sum4` shuffle loop is known to be converged.
- **With a trailing `asm volatile` trigger:** every thread must reach the end, so the warp stays live. Each of the 10 shuffle groups then gets `BRA.DIV` + `MOV` guards and an out-of-line `WARPSYNC.COLLECTIVE` / `ENDCOLLECTIVE` slow path (40 each).
- **Experiment** (nvcc, on copies): both of the following make the `<true>` instantiation 1232 lines, the same length as the plain one:
  - dropping the trigger;
  - moving it right after the wait.

**Cost.** On the converged hot path it is about 10 uniform branches plus about 40 moves in one warp per launch, tens of ns. `mix_update` runs once per deferred HC branch per layer.

**Suggestion, not required:**

- **Option 1:** drop the trigger in `mix_update`. The static check allows a kernel without one ("where present"). The cost is that its successor cannot be scheduled before it exits.
- **Option 2:** allow `wait; trigger;` as a leading pair. This is exact: a dependent's `griddepcontrol.wait` waits for the whole primary grid to finish and flush, wherever the trigger is. Check mode already triggers at entry. It needs a static-check rule change.

Revisit only if L3 lands near the +1.5 % line.

**Applied (2026-12-13, `a8e0821d`):** L3 landed on the line (session T), so option 2 went in before the default-off merge. `mix_update`'s PDL instantiation is +2 instructions; the static check allows the leading pair only for kernels listed in `EARLY_TRIGGER` (`src/pdl_tests.rs`) with a reason, tested by `pdl_static_check_early_trigger_annotation`.

## 6. Merge with `main` (item 4)

- **`native/moe.cu`:** `build_decode_descriptors` and `_fast` keep main's `SideMask side` argument, passed at both sites. `ww_pdl_wait<Pdl>()` now precedes the `static_assert`s. That is compile-time only, needed because the static check wants the wait as the first statement, and harmless. The route-topk V1 / V2 casts are correct.
- **`src/runtime_flags.rs`:** 76 switchable flags (the generator agrees).
  - The `WW_PDL` refusal takes `max(view, boot)` of `WW_DECODE_GRAPH`, so a graph boot keeps refusing `WW_PDL` after graphs are switched off at runtime. That is more conservative than before and fine.
  - A non-graph boot cannot switch graphs on at runtime (`WW_DECODE_GRAPH` accepts only 0 or the boot mode), so the reverse pair cannot arise.
- **`src/model.rs`:** `drop(pdl)` comes before `drop(items)`, and both identity tests are kept.
- **This review's merge of `34713c6c`:** own-output r5 touches `model.rs:2379-2495`, far from the PDL hunk, and no native file. No semantic overlap.

## 7. Plan (item 6) and GPU order

The steps are sufficient and close to minimal, with these changes:

1. **CPU first, when the host is free.** `cargo test --release --locked --features recipe-prefill,flashinfer-prefill` on `a9ff8c8f` (the unit count is 699 plus own-output r5's tests plus the new `preload_slots_follow_the_selected_kernel`), then the same with `pdl-check`, then Python. L0 is already done here (106 / 106 against `34713c6c`); re-run it on the image's commit if that differs.
2. **L1 (image built from the `review/pdl-lean-rebased` tip, flag unset).** The plan's `for img in ...` loop is about 60 minutes in one command. Start each of the three cold-boot arms as its own `nohup` job, poll at most every 60 s, one job at a time.
   - **Gate:** state it as "lean within the two production arms' range widened by ±0.3 %", so a production A/A spread above 0.3 % cannot fail lean by itself.
   - **If it fails while SASS passes:** the cost is host-side (preload and selection), so stop, as the plan says.
3. **L2:** identity 0 / 1 / check / 0 on a `pdl-check` test build, then racecheck, as planned. Each command under 10 minutes, in the background.
4. **L3:** `C P C` at one seed, as planned. Optional, about 2 minutes: while held at `WW_PDL=1`, flip `WW_EXPAND_PREPARE_V2` 1 → 0 → 1 between two `c1` phases. This exercises F1/F4. The gate is no poller timeout and no hang, with hashes unchanged.
5. **L4:** merge `review/pdl-lean-rebased` (it carries main and F1), then `WW_PDL=1` in the production profile if L3 passes.
