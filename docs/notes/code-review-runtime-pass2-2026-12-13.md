<!-- status: record
conclusion: Second read-only CPU review of the Rust GPU runtime (main ff5bfeef). The first-pass fixes on main do what they claim. R1 + F1 compose correctly: a single timeout fails exactly the step it happened in, whether the early check or the late check catches it, and aborts never fail a step. The test_want hook and the epoch are independent, aborted waits leave the sequence numbers consistent, and every path that can enqueue a hop wait starts a new epoch. The resident-dispatch H1/L1 fixes are on main. The hot-path OnceLock caches are filled after normalize_process_env and the CLI overrides, and no runtime flag is cached. No new High or Medium finding; nine Lows noted. R2, R3, R5-R10 and R12 are still open. Production (white-whale:a6c6072) predates the R1, F1 and F2 merges; their GPU gates have not run.
link: code-review-runtime-2026-12-13.md
-->
# Code review, second pass: GPU runtime, Rust side, 2026-12-13

A second read-only review of the GPU runtime's Rust side, for whoever schedules the runtime fixes and their GPU gates.
It checks the first pass ([code review](code-review-runtime-2026-12-13.md)) and how main combines today's merges.
CPU only: nothing ran on a GPU, so every statement is "verified by reading" unless a CPU test is named.

## 1. Scope and method

- **Base:** `origin/main` at `ff5bfeef`. Production settings are judged against
  [deploy/profiles/tp2-prefill.yml](../../deploy/profiles/tp2-prefill.yml): `WW_DECODE_FUSE=hop`,
  `WW_HOP_FUSION=staging,tp,collect`, `WW_HOP_FUSION_TP_RETURN=direct`, `WW_SPEC_VERIFY_SPLIT=64`,
  `WW_SPEC_VERIFY_PREFETCH=8`, `WW_COLD_PLAN=/plans/cold-planning.json`, `WW_PREFIX_QUEUE_PIN=1`. Resident dispatch
  is off.
- **Files:** `src/runtime*.rs`, `src/model.rs`, `src/batch.rs`, `src/hop.rs`, `src/moe.rs`, `src/moe/*`,
  `src/decode_fuse.rs`, `src/pdl.rs`, `src/decode_graph.rs`, `src/draft*.rs`, `src/spec_*`, `src/env.rs`,
  `src/prompt_lanes_forward.rs`, `src/parallel_dense.rs`. Native code was read where the Rust contract depends on
  it: `native/hop.cu`, `native/decode_fuse.cuh`, `native/dense.cu`, `native/parallel_dense.cu`, `native/moe.cu`,
  `native/sample.cu`.
- **Inputs:** the first pass, the [native-timeouts review](native-timeouts-2026-12-13-review.md), the
  [resident-dispatch review](resident-dispatch-2026-12-13-review.md),
  [decode-fuse review §8](decode-fuse-2026-12-13-review.md#8-timeout-check-placement-addition-2026-12-13) and the
  [env-parsing review](env-parsing-2026-12-13-review.md).
- **Rules:** only High and Medium findings get a section; Lows go in the noted list (§4).

## 2. Verification of the first pass and today's merges

### 2.1 First-pass findings

| Id | Claimed | Verified on `ff5bfeef` | Evidence |
|---|---|---|---|
| R1 | Fixed: late check after `finish_decode` | Yes. Composition with F1: §2.2 | `src/model.rs:3954` (early), `src/model.rs:3987` (late, through `fail_group_on_timeout`, `src/model.rs:4433-4445`); CPU test `hop_timeout_in_a_last_poller_fails_its_own_step` |
| R2 | Open | Still open: `/health` returns 200 unconditionally; the worker's panic surfaces only at `join` after `axum::serve` returns | `src/api.rs:1389`, `src/api.rs:1507-1509` |
| R3 | Open (suspected) | Still open: no code classifies sticky CUDA errors | `src/api/scheduler.rs:1056-1090` |
| R4 | F2 greedy floor | Fixed at the request boundary for `temperature` and both thinking-temperature spellings, and for the `WW_THINKING_TEMPERATURE` flag | `src/api.rs:509`, `src/api.rs:523`, `src/spec_sampling.rs:176-182`, `src/thinking_temperature.rs:52` |
| R5 | Open | Unchanged (not re-read beyond the acquire order) | `src/moe.rs` `acquire_routed` |
| R6 | Open | Open: `RouterDrain::arm` still follows `stage_hidden` | `src/moe.rs:9348-9349`, `src/moe.rs:9370-9371` |
| R7 | Open | Open: `eviction_candidate(u64::MAX)` | `src/moe/scratch_preflight.rs:140` |
| R8 | Open | Open: a failed optional promotion fails the step | `src/moe/dispatch.rs:500` |
| R9 | Open | Open: `rt.to_device(&ring)` without `step_outliving` | `src/draft_rotation.rs:142` |
| R10 | Open | Open (code unchanged) | `src/prompt_lanes_forward.rs`, `src/batch.rs:182-185` |
| R11 | Env-parsing branch | Fixed: `debug_sync_with` / `trace_act_with` read `OnceLock` caches and build their labels lazily | `src/runtime.rs:1481-1490`, `src/runtime.rs:2137-2150` |
| R12 | Open | Open: on a failed fence the plain pointer is neither queued nor freed | `native/dense.cu:367-372` |

### 2.2 R1 + F1 composition: one timeout fails exactly one step

| Ordering | What happens | Verdict |
|---|---|---|
| Early-caught | The poller times out before the forward's last host wait. It counts the timeout and then stores the abort word: status write, fence, release (`native/hop.cu:233-243`; folded spins `native/decode_fuse.cuh:145-153`). `check_step(Early)` sees the new total and fails the step (`src/hop.rs:688-702`). Fusion is turned off. The other arm of the match runs no late check (`src/model.rs:3990-4001`) | Correct. Later waits of the step on that GPU abort after 100 µs; aborts are not in `ds_hop_counters` (`native/hop.cu:762-776`), so the next step passes |
| Late-caught | The poller times out after layer 39's route read-back. The read-back in `finish_decode` is ordered after every poller of the step on both GPUs: each consumer waits on its legacy stream, and the TP head and the split selection read both GPUs' last layer. `check_step(Late)` fails the group (`src/model.rs:3987`) before `step_batch` returns | Correct. The scheduler streams and stores prefixes only after `step_batch` returns, and drops failed sessions (`src/api/scheduler.rs:1076-1111`) |
| Abort-only | An abort needs the current epoch in the abort word, and only a timeout of the same epoch on the same GPU stores it. The host takes a new epoch per `forward_layers` call or prompt-lane pair and never uses 0 (`native/hop.cu:782-786`). The epoch is a kernel argument, so PDL cannot leak it into another step | No abort without its timeout; aborts never fail a step (CPU test `hop_fusion_aborts_never_fail_the_next_step`) |
| `test_want` hook vs epoch | The hook only moves `want` 2^62 ahead (`native/hop.cu:560-569`) for both the poller and the folded take (`native/hop.cu:587`, `:661`). The stalled wait then times out like a lost signal and stores the epoch like any other timeout. A taken spin that is not folded relaunches with the same `want` and epoch (`ds_hop_spin_launch`, `native/hop.cu:677`) | Independent; the GPU expectations (`timeouts 1 / aborts 9`) follow |
| Aborted wait into the next step | `pending` is cleared and `seq` advanced at enqueue (`native/hop.cu:593`, `:669`). Flags only grow, so the next wait asks for a higher number than any late producer of the failed step can publish. Fusion is off after the failing check, so no fused wait reads a landing that a late producer may still write | Consistent |
| `clear_direct` on every path that can enqueue a hop wait | Called by `forward_layers` (`src/batch.rs:732`, every single-lane decode and prompt step) and by the prompt-lane pair (`src/prompt_lanes_forward.rs:260`). `forward_layers_lanes` (`src/batch.rs:248`) and `forward_layers_two_chunks` (`src/batch.rs:541`) do not call it. Today they cannot fuse: hop refuses `WW_DECODE_PIPELINE`, `WW_HOMES` and `WW_DECODE_GRAPH` at boot (`src/hop.rs:268-280`), `WW_DECODE_GRAPH` can only be switched to 0 or the boot value at runtime (`src/runtime_flags.rs:1305`), and a prompt chunk (`target_prefill`) fuses no channel (`src/moe.rs:9124-9134`, `src/parallel_dense.rs:566-575`) | Covered for every path that fuses (latent gap: N6) |
| Fused-call failure | `ds_tp_project_fused` drains both devices on error (`native/parallel_dense.cu:784-789`); the Rust side turns fusion off and fails the step (`src/parallel_dense.rs:598-601`). Every taken wait is either folded or relaunched as the plain poller before the projection's first launch (`native/dense.cu` `flush_spin`, `project_impl`; `native/moe.cu:4106-4130`) | Correct; no taken wait is dropped on a success path |

### 2.3 Today's other merges

| Change | Verified |
|---|---|
| Resident dispatch H1 (`land_wait` before a second upload) and L1 (ring full by distance) | On main: `src/moe.rs:2874` (`acquire_for_group`), the prefetch path `src/moe.rs:5585`, `src/moe/dispatch.rs:596-598`. Every slot insert goes through `publish_slot` or `touch`. An in-flight promotion slot is in neither `slots` nor the eviction order, so `capacity()`, `reserve`, the adaptive cap and the scratch preflight cannot free it. The ring sequence skips 0, and 2^32 is a multiple of the ring size, so the wrap is safe |
| Resident dispatch, error paths | `drain` pops before `process`, so a failed report is never read twice. Device restore happens before every `?`. `DeviceCache::drop` syncs the promotion stream before it frees events and slots. Remaining edges: N3, N4 |
| Hoisted normaliser (`WW_SPEC_VERIFY_HOIST_Q`, off) | The join runs on every return of `ds4_spec_verify_split_ex`, including the validation error (`native/sample.cu:1196-1210`). `HoistedNorm::drop` joins or parks the join during a recording (`src/runtime.rs` `HoistedNorm`). A failed join falls back to `cudaEventSynchronize`, or keeps the slot retired |
| `WW_DECODE_FUSE=hop` | Armed only around the target forward (`src/model.rs:3939-3943`), dropped before the early check. Refused during capture (`ds_hop_wait_take`, `native/hop.cu:648`) |
| `WW_SPEC_VERIFY_PREFETCH=8` | Vector loop bounds and tail: the vocabulary of 129,280 is 505 ids per lane, i.e. 63 groups of 8 plus 1, folded in the plain loop's order. The depth is validated on both sides (`src/spec_verify_split.rs:120-157`). The split tests cover prefetch 0, 8 and 16 |
| Hot-path env caching | `normalize_process_env` runs first (`src/main.rs:196`), then the CLI's `WW_DRAFTER` / `WW_SPEC_K` (`src/main.rs:214-217`), then `check_boot` (`src/main.rs:222`). No cached value is read before that, and the engine sets no `WW_*` afterwards. No name moved behind a `OnceLock` is a runtime flag. Readers that cache a boot value check their `Override` cell first (`src/confidence.rs:470-489`, `src/moe/adaptive_cap.rs` `settings`). Every literal name passed to `env::int_or` / `int_opt` is registered in `env::INTS`, so the unregistered-name panic is unreachable |
| Size boundaries (C6, 404k) | No kernel or path changes at a size the identity gates miss. Landing capacities cover every fused use (`src/hop.rs:254-263`). Producer and consumer share one decision (`src/hop.rs:468-471`). Rows above the bound fall back with a count and never turn fusion off. Positions stay `i32`-safe to 1M |
| Planning cold plan | Loaded at boot; a missing file fails the boot (`src/runtime.rs:2069-2074`). The path is part of the prefix-tier key (`src/prefix.rs:192`) |

### 2.4 Production state

- **Production predates the fixes.** The production image `white-whale:a6c6072` does not contain the R1 merge
  (`beed8edf` is not its ancestor), nor F1 and F2, which were merged after it.
- **Hop fusion runs with the old checks.** Production therefore runs `hop` with the early check only, so R1's failure
  mode (a timeout in the step's last pollers commits that step) is live.
- **GPU gates not run.** No record shows the gates as run:
  - `cuda_hop_late_timeout_fails_its_own_step`;
  - `cuda_hop_timeout_aborts_the_step`;
  - the hop bracket (native-timeouts review §6).
- **Action:** schedule those gates and roll the image. No code change is needed.

## 3. New findings

No High or Medium finding. The Lows are in §4.

| Id | Severity | Finding | File:line | Trigger |
|---|---|---|---|---|
| — | — | none | — | — |

## 4. Noted (Low)

- **N1, second timeout after an early failure.** When the early check fails a step, no read-back follows
  (`src/model.rs:3990-4001`). A second, independent timeout on the other GPU in that step is counted after the check
  and fails the next step.
  - **Scope:** one extra failed step, needs two faults; fusion is already off. Same class as the "not covered" item
    of [decode-fuse review §8](decode-fuse-2026-12-13-review.md#8-timeout-check-placement-addition-2026-12-13).
  - **Fix:** in the error arm, when hop fusion is configured, synchronize both devices and then fold the counters
    into `SEEN_TIMEOUTS` without failing again.
  - **Test:** extend the CPU model of `hop_timeout_in_a_last_poller_fails_its_own_step` with a second timeout after
    the early check.
- **N2, late check before the read-back.** The late check is ordered after the pollers only through the read-back. If
  every session's `finish_decode` fails before it reads anything back (a `resolve_feed` error), the late check runs
  early and a last-poller timeout fails the next step.
  - **Scope:** needs an error first.
  - **Fix:** a device sync before the late check when no session read back.
- **N3, unserved-route check fails a later step (resident dispatch, off).** A layer-39 report is drained in the next
  step, so `missing > 0` fails that step (`src/moe/dispatch.rs:507-515`; drains at `src/moe/dispatch.rs:645`,
  `:657`).
  - **Scope:** needs table corruption on a covered layer.
  - **Fix:** drain pending reports at the end of `decode_group`, before the late hop check.
- **N4, failed promotion copy wedges dispatch.** A failed promotion copy stays in `promoting`, and every
  `land_promoted` fails afterwards (`src/moe.rs:2559`).
  - **Scope:** only after an async copy error, which is sticky (R3 territory).
  - **Fix:** remove the entry and free its event and slot after a stream sync.
- **N5, lookup steps above the row bound never fuse (perf).** The bound is 48 rows with production `WW_MAX_SEQS=6`,
  `WW_SPEC_K=7`, `WW_SPEC_K_SOLO=9` (`src/hop.rs:241-247`). `WW_OUTPUT_LOOKUP=repeated` steps above it take the
  event path, counted in `hop_fusion_*_fallback_rows`. Exact; speed only.
- **N6, latent epoch gap.** `forward_layers_lanes` and `forward_layers_two_chunks` start no new abort epoch and
  clear no direct records (`src/batch.rs:248`, `src/batch.rs:541`). This is inert while hop refuses those paths.
  - **Fix:** call `hop::clear_direct()` at their start before any of them is audited for fusion.
- **N7, identity test misses mixed fold states.** `cuda_decode_fuse_identity` runs one session (at most 10 rows), so
  it never exercises a step that mixes folded and declined (`ds_hop_spin_fits`) waits. Only the harness C6 gate does.
  - **Test to add:** a two-to-six-session arm compared with the mask-0 control that logs `decode_fuse_declined_grid`.
- **N8, confidence trace names the boot threshold.** After a runtime `WW_CONFIDENCE_THRESHOLD` change, the
  `draft-confidence` trace still names the boot threshold: `legacy_thresholds` reads the environment, not the cells
  (`src/confidence.rs:537-551`, `src/confidence_policy.rs:209`, `:292`). The gate applies the runtime value; only the
  replay name is wrong.
- **N9, `getenv` per prompt decision.** `tp2_prefill_enabled` calls `getenv` once per prompt decision
  (`src/moe.rs:1422-1423`, `src/moe.rs:3303-3305`). Negligible against a chunk; a `OnceLock` would match the rule
  in [CONTRIBUTING.md](../../CONTRIBUTING.md#reading-the-environment).

## 5. Tests run (CPU)

| Run | Result |
|---|---|
| Engine `cargo test --release --locked --features recipe-prefill,flashinfer-prefill --bin white-whale -- hop_ fail_group dispatch ring_full residency hoisted` (`tools/ww_build.sh`, `ff5bfeef`) | 35 passed, 10 ignored (GPU), 0 failed |
| Of those, the fixes' own tests | `hop_timeout_in_a_last_poller_fails_its_own_step`, `hop_fusion_aborts_never_fail_the_next_step`, `hop_fusion_abort_word_ends_a_failed_step_within_one_poll`, `ring_full_counts_the_distance_to_the_oldest_unread_report`, `hoisted_norm_dropped_during_a_graph_recording_joins_after_it`, `hoisted_and_prefetched_normalisers_match_the_plain_launch_bit_for_bit`: ok |

The full engine suite was not rerun: this branch changes only this note.
