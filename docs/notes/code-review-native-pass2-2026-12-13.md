<!-- status: record
conclusion: Second read-only pass over native/ (main ff5bfeef), CPU only. The first-pass fixes F1-F3 do what they claim: the hop abort word covers every poller variant, both spec-verify kernels share one block-uniform fallback, and the F3 barrier precedes every atomicAdd. No new High or Medium finding. Eight Low: the decode-lane path never starts an abort epoch (benign: fusion turns off after the first timeout), the spin residency bound counts threads only, the dispatch builder neither places nor counts an out-of-range expert id, F4's null padding expert stays open, the tmpxft rewrite scans the whole object, the toolchain key omits the host compiler binary, and two naming or occupancy notes. Build: pid zeroing touches only local symbol names in .strtab; objects carry no checkout path; production values pass the strict native env parsing.
link: code-review-native-2026-12-13.md
-->
# Code review, second pass: `native/` (2026-12-13)

Read-only second review of the engine's CUDA kernels and the native build after today's merges. It is for whoever
schedules kernel fixes or the next GPU test session. Nothing was changed; every finding is a proposal.

## 1. Scope and method

- **Tree:** `main` `ff5bfeef`. The native diff against the production image's commit `a6c60726` (session AC) covers
  `hop.cu`, `decode_fuse.cuh`, `sample.cu`, `moe.cu`, `env_flag.cuh`, `env_check.cu`, `build.rs` and
  `build_support/nvcc.rs`, plus the strict env reads in `dense.cu`, `parallel_dense.cu`, `attention_index.cuh`,
  `pool_lifetime.cuh`, `pool_pressure.h`, `decode_graph.cu`, `recipe_prefill.cu` and `release_trace.cuh`.
- **Earlier records:**
  - the first pass: [code-review-native-2026-12-13.md](code-review-native-2026-12-13.md) (F1–F15, §6 fix status);
  - the review of the fixes: [native-timeouts-2026-12-13-review.md](native-timeouts-2026-12-13-review.md).
- **Configuration assumed:** the production profile `deploy/profiles/tp2-prefill.yml`. It sets `WW_DECODE_FUSE=hop`,
  `WW_HOP_FUSION_TP_RETURN=direct`, `WW_FAST_BUILD=1` and `WW_HALF_COLLECT=1`; `WW_RESIDENT_DISPATCH` stays unset.
- **Compiler checks (CPU only, CUDA 13.5, `-arch=sm_120f`, the `build.rs` flags):**
  - `tools/sass_diff.py --base a6c60726` (moe.cu with the recipe flags);
  - `cuobjdump -res-usage` on both object sets; `-Xptxas -v` on `sample.cu` from both trees;
  - two compiles of `hop.cu` compared byte by byte;
  - every object in the shared nvcc cache (44) scanned for `tmpxft_` names, with the ELF section of each hit.
- **Labels:** "verified" = traced in the source on both sides; "measured" = shown by a compile or a binary scan.

## 2. First-pass fixes: verification

| Fix | Question | Result | Evidence |
|---|---|---|---|
| F1 | Who writes the abort word | Only a wait that timed out, after its status writes and two system fences; system-scope release | `native/hop.cu:235-243`, `native/decode_fuse.cuh:145-153` (verified) |
| F1 | Store scope and readers | `st.release.sys` into `accum[16]` (own 128-byte line of a 32-word buffer zeroed at boot); readers on the same GPU use `ld.acquire.sys` | `native/hop.cu:50-51,348-349` (verified) |
| F1 | Load after 100 µs | Read only when `waited > WW_HOP_ABORT_AFTER_NS` (100,000 ns). SASS of the folded `prepare<false>(FuseSpin)`: the tight loop is timer, `ISETP.GE.U64 … 0x186a1`, branch, flag load; the abort `LDG.E.64.STRONG.SYS` sits behind that branch | `native/hop.cu:226`, `native/decode_fuse.cuh:86,130` (measured) |
| F1 | Epoch per launch | A kernel argument taken from `g->epoch` at enqueue: `ds_hop_wait`, `ds_hop_wait_take` → `HopSpin::epoch`, `ds_hop_spin_launch`, the boot warm-up, the test hook | `native/hop.cu:424,588,667,680,833` (verified) |
| F1 | Every poller variant | One device loop for each family: `hop_poll_kernel` and `fuse_spin_cta`. Every folded consumer calls `fuse_spin_cta`: `hop_interleave_split(FuseSpin)`, `prepare(FuseSpin)`, `mx_project(FuseRound, Spin)`, `scatter_peer_spin`. No other `ld.acquire` spin in `native/` | `native/hop.cu:281`, `native/dense.cu:688`, `native/mxfp8.cuh:167`, `native/moe.cu:4018` (verified) |
| F1 | Counting | Aborts go to `aborts` only; `ds_hop_counters` returns timeouts only, so an abort never fails the next step | `native/hop.cu:245-248,762-776` (verified) |
| F1 | Epoch start | `ds_hop_step_begin` runs from `hop::clear_direct` in `forward_layers` and `pair_layers` only; the decode-lane forward never calls it ([N1](#4-low-findings-noted)) | `src/batch.rs:732`, `src/prompt_lanes_forward.rs:260` (verified) |
| F2 | Both verify kernels | `spec_verify_rows` and `spec_verify_finish` call the same `spec_norm_unusable` and `spec_verify_fallback`; the acceptance requires `isfinite(px) && isfinite(qx)` in both | `native/sample.cu:763-781,818-831,1015-1029` (verified) |
| F2 | Uniform fallback | `a`, `b` come from `block_max_sum` (shared total) in `rows`; in `finish` every thread folds the same 16 global states in the same order, so `unusable` is block-uniform and the fallback's barriers are not divergent | `native/sample.cu:519-535,962-966,1016` (verified) |
| F2 | Split copies | `spec_verify_part` has no fallback and needs none: `finish` overwrites `pick` when the norms are unusable; the norm kernels are unchanged | `native/sample.cu:967-1001` (verified) |
| F2 | Shared memory reuse | `block_best`'s static `warps[8]` serves both calls in one kernel; a `__syncthreads()` separates the first call's reads from the fallback's writes | `native/sample.cu:25-38,816-819,1013-1018` (verified) |
| F3 | Barrier placement | `missing = 0`, then `__syncthreads()`, both at top level before any divergent code and before the first `atomicAdd(&missing, c)` | `native/moe.cu:1736-1749` (verified) |
| F3 | Siblings | The fast and dispatch builders store `missing`, `dummy` and `cold_routes` before their first barrier | `native/moe.cu:1841-1842,1996-1998` (verified) |

## 3. Summary of new findings

No High or Medium finding. The Low findings, for the record:

| ID | Severity | Finding | File:line | Trigger |
|---|---|---|---|---|
| N1 | Low | The decode-lane forward starts no abort epoch and clears no direct record | `src/batch.rs:248` (`forward_layers_lanes`); `native/hop.cu:782` | Two-home or pipelined decode; benign because the first timeout turns fusion off for the process (verified) |
| N2 | Low | `ds_hop_spin_fits` bounds a spinning consumer by threads only, not by registers or shared memory | `native/hop.cu:632-636,363` | A future spin consumer with many registers per thread (verified latent) |
| N3 | Low | The dispatch builder neither places nor counts a route whose expert id is out of range | `native/moe.cu:1993,2002-2009` | NaN router logits (first-pass F8) with `WW_RESIDENT_DISPATCH=1` (verified by reading) |
| N4 | Low | First-pass F4 (null padding expert) stays open; the dispatch builder inherits it | `native/moe.cu:2063-2079` | A layer with no resident expert on one device (verified latent) |
| N5 | Low | `normalise_tmpxft` rewrites the pattern anywhere in the object, not only in `.strtab` | `build_support/nvcc.rs:175-192` | A future object whose code or fatbin bytes match the pattern (measured: no such hit today) |
| N6 | Low | The cache key hashes the host compiler's `--version` and the `cc1plus` path, not the binary | `build_support/nvcc.rs:196-221` | An in-place compiler rebuild with an unchanged version string |
| N7 | Low | `WW_HOP_ABORT_AFTER_NS` is a compile-time constant with an environment-variable name | `native/decode_fuse.cuh:86`, `native/hop.cu:55` | A user sets it and expects an effect (the unknown-name warning fires) |
| N8 | Low | `spec_verify_rows` 40 → 48 registers, `spec_verify_finish` 40 → 46 | `native/sample.cu:782,1003` | Only a grid above ~940 rows could notice (measured) |

## 4. Low findings, noted

- **N1 decode lanes.** `forward_layers_lanes` (two homes, `WW_DECODE_PIPELINE`) runs on the legacy streams, so hop
  can fuse there, but it never calls `clear_direct`. Its waits carry the epoch of the last `forward_layers` call.
  - All waits of a lane step share that epoch, so a failed lane step still aborts within ~100 µs per wait.
  - A healthy wait can never be aborted: `hop::disable` is permanent after the first timeout (`src/hop.rs:631`).
  - `DirectSlotGuard` already keeps direct records inside their call.
  - Fix: call `crate::hop::clear_direct()` at the top of `forward_layers_lanes`; extend the CPU test
    `hop_fusion_abort_word_ends_a_failed_step_within_one_poll` with a lane forward.
- **N2 residency bound.** `resident_threads` is SMs × max threads per SM. The heaviest spin consumer today is
  `mx_project<false, 4, true>`, measured at 56 registers × 128 threads:
  - registers allow 9 resident CTAs per SM; the bound allows 6 per SM on average;
  - the hop push (26 registers, 256 threads) still finds room.

  A consumer above ~85 registers at 128 threads would pass the check without being fully resident. Fix: use
  `cudaOccupancyMaxActiveBlocksPerMultiprocessor` for the kernel at hand. Test: a static check that lists every
  `fuse_spin_cta` caller with its `-res-usage` registers.
- **N3 dispatch builder, invalid expert.** A packed route with `ex[i] >= E` (the router's `0x7fffffff` sentinel)
  matches no thread:
  - it is in neither `missing` nor `cold_routes`, so the host's "every route is placed or counted" check passes;
  - its `weighted` slot keeps the previous layer's value.

  Fix: count `ex[i] < 0 || ex[i] >= E` into `missing` in the staging loop (one compare). Test: a dispatch test with
  one route set to `0x7fffffff`, expecting `missing == 1`.
- **N4 null padding expert.** `dummy` takes the first resident slot only. `covered()` (`src/moe/dispatch.rs:305`)
  accepts a layer whose device side is all cold, so `WW_RESIDENT_DISPATCH=1` reaches the null pointer of F4 on such
  a plan. The shipped cold plans leave 270+ resident experts per layer (first-pass F4), so it is latent today. Fix: fall back to the first
  non-zero `cold[e]` in the dispatch builder.
- **N5 tmpxft rewrite.** Measured on the 44 cached objects and two fresh `hop.cu` compiles:
  - 1 or 2 hits per object, all in `.strtab`;
  - each hit is a local `FILE` symbol or a local `_GLOBAL__sub_I_tmpxft_…` function;
  - the two compiles differ in exactly 3 bytes, all inside the pid field;
  - no object contains the checkout path.

  The rewrite is the same length and touches names only, so offsets and checksums do not move. Restricting it to
  the `.strtab` section range would make that true by construction.
- **N6 toolchain identity.** `cicc` and `ptxas` are covered through `nvcc --version`. Fix: hash the `cc1plus` file
  content, as for the dependencies.
- **N7 constant name.** Rename to `WW_HOP_ABORT_AFTER_NS_DEFAULT` or a non-`WW_` name, or document it as
  compile-time in CONFIGURATION.md.
- **N8 registers.** At 256 threads, 48 registers allow 5 resident blocks per SM instead of 6. Production launches
  one block per verified row (a few to a few dozen) on 188 SMs, so occupancy does not bind. No spills, no stack.

## 5. Next tier: checked and found sound

| Area | Result |
|---|---|
| Archive determinism | `ar crsD` zeroes member times, uids and modes. Members are added in sorted source order, and the old archive is removed first (`build.rs:236-244`). The objects differ only in the zeroed pid field, so the archive depends on the sources, flags and toolchain only |
| Cache key coverage | `nvcc -M` lists every local header, including the `-include`d `release_trace.cuh` (checked on `hop.cu`). No `#include` in `native/` sits under `__CUDA_ARCH__`. Feature flags (`-DWW_PDL_CHECK`, recipe, FlashInfer) are arguments, so they are in the key |
| Parallel nvcc memory | Peak RSS of the largest units: `attention.cu` 0.63 GiB, `moe.cu` 0.37 GiB, `dense.cu` 0.36 GiB; 8 workers fit the wrapper's 24 GiB cap |
| Strict native env parsing | The table in `env_check.cu` matches the 32 strict read sites one for one. Every read is cached in a function-local static |
| Values production passes | Native-table names in the production profile, `compose.yml` and the workstation template take `0`/`1`, `4` (`WW_COLLECT_SLICES`, `WW_WOB_SLICES`) and `direct` (`WW_HOP_FUSION_TP_RETURN`); all parse. `WW_EXPERT_FLAT:` passes the host value through |
| Rust and native agreement | Rust trims `WW_HOP_FUSION_TP_RETURN`, native does not. A padded value fails the boot through `ds_env_native_check` rather than being read differently. The four runtime-flag readers outside the table accept exactly what their `FLAGS` validators accept |
| SASS on the production path (vs `a6c60726`) | Spin kernels +36 to +49 instructions each (abort and timeout paths only); registers unchanged except `hop_poll_kernel` 16 → 20 (one 32-thread CTA). `build_decode_descriptors` +1 instruction, 40 registers. No spills or stack frames in any changed function |
| Dispatch builder and gather | Host bounds `batch × K ≤ 384`; descriptor storage holds `max_rows = max_jobs = batch × K` and 16 count words (`counts[3]` fits). The report's payload is fenced before the sequence word; sequence 0 is never used, so a zeroed slot never reads as published. `gather_peer_dev_n` exits at the peer's `counts[0]` |

## 6. Tests to add (no GPU unless stated)

- N1: the CPU abort-word test with a decode-lane forward between two steps (the epoch must advance).
- N3: GPU, `src/moe/dispatch_tests.rs`: one route with expert `0x7fffffff`, `missing == 1` in the report.
- N4: GPU, the same file: a layer whose slot table is empty on one device under dispatch; no fault, padded rows unread.
- N5: `tests/nvcc_cache.rs`: a synthetic ELF with the pattern outside `.strtab` must stay unchanged.
