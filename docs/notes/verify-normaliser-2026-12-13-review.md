<!-- status: record
conclusion: MERGE-with-fixes. Review of feature/verify-normaliser (3ba5fc7e, includes origin/main) for WW_SPEC_VERIFY_HOIST_Q (e1) and WW_SPEC_VERIFY_PREFETCH (e2). No blocking finding. Streams and events are correct: per-device non-blocking side stream (registered), DisableTiming events created on the drafting device, the q rows and the warp-state buffer are owned by the round until the join is enqueued on the current stream, one slot per in-flight round, every path joins or retires the slot. SASS reproduced: the 20 old sample.cu functions are byte-identical to main; the new p-only and q-only depth-0 kernels have the same multiset of float instructions (opcode, modifiers, constants) as spec_verify_norm, only scheduled differently; prefetch 8 and 16 add exactly 8 and 16 copies of the per-entry block; 29-40 registers, no spills. One low fix: a hoisted half dropped during a decode-graph recording joined with a host event wait inside a thread-local capture (unreachable today); the join is now parked and run after the recording. Doc fix: the slot-exhaustion decline. GPU gates unchanged: the two GPU identity tests, then the held bracket at -0.08 ms per step at both seeds.
link: planning-gap-round2-2026-12-13.md
-->
# Review: split-verify normaliser levers (`WW_SPEC_VERIFY_HOIST_Q`, `WW_SPEC_VERIFY_PREFETCH`), 2026-12-13

Independent CPU-only review of `feature/verify-normaliser`, for whoever runs the GPU session or merges the branch.

- Design and evidence: [round-2 note §6](planning-gap-round2-2026-12-13.md#6-built-the-split-verify-normaliser-levers-e1--e2-2026-12-13).
- Plan: [verify-normaliser.md](../../benchmarks/harness/plans/verify-normaliser.md).

## 1. Verdict and branches

**MERGE-with-fixes.** No finding blocks the GPU tests or the bracket; the fixes are pushed.

| Branch | Commit | Content |
|---|---|---|
| `feature/verify-normaliser` | `3ba5fc7e` | reviewed (includes a merge of `origin/main`) |
| `review/verify-normaliser-fixes` | on top | F1 fix + test, F2 doc fix, this note |

Engine tests on the fixes head: 764 + 6 + 14 passed (§6).

## 2. Findings, by severity

| # | Severity | Finding | Failing scenario | Status |
|---|---|---|---|---|
| F1 | Low | `HoistedNorm::drop` during a decode-graph recording called `ds4_spec_verify_norm_join`, which then does `cudaEventSynchronize`. Under `cudaStreamCaptureModeThreadLocal` a host wait is a prohibited call (the repo's own `decode_graph.cu` header): it invalidates the recording, the fallback sync fails too, and the slot is retired with no ordering. The parked q and warp buffers then return to the pool after the recording, unordered against the side kernel | A sampled round's `Draft` dropped inside `run_region`. Not reachable today: drafts are set, taken and cleared in `propose_many`, `finish_decode`, `finish_tree` and session teardown, all outside a recording; the verification cannot run inside one (`Runtime::buffer` refuses) | **Fixed:** the join is parked in a thread-local list and run in `release_capture_drops` before the parked buffers return. Test `hoisted_norm_dropped_during_a_graph_recording_joins_after_it` |
| F2 | Low (doc) | The `WW_SPEC_VERIFY_HOIST_Q` note in `tools/configuration.toml` listed the capture, prompt-lane and recording declines but not the slot-exhaustion one | A reader seeing `verify_hoist_declined` > 0 outside captures had no explanation | **Fixed:** note names the 64-slot limit; CONFIGURATION.md regenerated |
| F3 | Info | A drop while an HC side tail is open (`ds_hc_side_begin` puts a non-blocking stream in `ds_capture_streams`) waits on that stream; legacy-stream reuse of the freed buffers is ordered only after `ds_hc_side_join` | A draft dropped between `ds_hc_side_begin` and `_end` | Not fixed: unreachable (no session state changes inside a layer tail) |
| F4 | Info | `ds4_spec_verify_hoist_counters` (hoisted, joined, declined) is exported but never read. Hoisted − joined would be a gauge of held slots | A slot leak would only show as rising `verify_hoist_declined` | Not fixed: wire it to `/metrics` if the lever is promoted |
| F5 | Info | A CUDA failure inside the hoist (side stream or event creation, record) fails the step instead of declining | Only on a CUDA error, which is fatal elsewhere too | Accepted |
| F6 | Info | `parse_prefetch` accepts leading zeros (`08`, `016`) | Same as 8 / 16 | Harmless |
| F7 | Info | Plan gate G1 (greedy `plan1` hash) cannot see these levers: the hoist and the split run only on sampled rounds (T > 0) | — | Keep as a safety check; G2 (T = 1 identical text) is the real gate |

## 3. Streams, events and lifetimes (e1)

| Question | Answer (code read) |
|---|---|
| Side stream ownership | One per device in `spec_hoist[device]`, created lazily under the device mutex after `cudaSetDevice(device)`, non-blocking, through `ds_create_stream` (registered for the lifetime fences). Never destroyed (process lifetime) |
| Events | `drawn` and 64 `done[s]`, all `cudaEventDisableTiming`, created on the same device. `drawn` is recorded on `ds_stream()` (the legacy stream outside lanes and captures) after the draw's kernels; the side stream waits it, runs the q half, records `done[s]` |
| Same device for producer and consumer | Yes. The q rows, the warp buffer and the side stream are on the drafting device; the verification uses the hoisted half only when `h.device == self.device` (and `Mode::Exact` already requires q on the verifying device) |
| q rows between draw and verify | Owned by `Draft.q` until the round is verified or dropped; `q_norm` is declared before `q` in `MarkovDrawn` and `Draft`, and `norms` after `qs` in `markov_sample_batch`, so the join is always enqueued before the q rows return to the pool |
| Warp buffer | A `pooled_buffer` (arena bypass) owned by `HoistedNorm`; the p half writes only p slots, the side kernel only q slots (disjoint 8-byte states); `Drop` runs before the `warps` field is dropped |
| Pool reuse race | None: every later user of a returned buffer is on the legacy stream (or a blocking lane stream ordered behind it), which already waits `done[s]` |
| Join | `cudaStreamWaitEvent(ds_stream(), done[s])`: no host sync. Taken in `ds4_spec_verify_split_ex` after the p half and before `spec_verify_part`, on every return path (validation error, launch error) |
| Dropped rounds | `Drop` enqueues the same wait (µs of host time, no sync). Drops happen on tree rounds, plain-rule rounds (selected logits), filtered halves and cancelled sessions |
| Slots | One held per in-flight round (a round lives within one draw-to-verify window); released by the join; a failed join retires the slot. 64 per device is far above the session count |
| Decline coverage | `ds_capture_streams[device]` is non-null for prompt lanes, HC side tails and decode-graph recordings, and `ds_dg_capturing()` covers the recording too. The draw never runs inside any of them, so in practice the decline is slot exhaustion only |
| C6 / consecutive rounds | One `HoistedNorm` per session per round. Round N's join is enqueued before round N's q rows are freed; round N+1's draw (which may reuse them) follows on the legacy stream, and the in-order side stream finishes N's half before N+1's |
| PDL | `sample.cu` has no `ww_launch`: the draw and the verification kernels are plain launches. The side kernel runs concurrently with the target forward's PDL chains but is joined only by a full event dependency before `spec_verify_part`; no programmatic edge is involved |
| Runtime flips | Cells change only at the top of the scheduler loop. The hoist is latched by the existence of `q_norm` at the draw; the split and the depth are read at the verification. Every mix is bit-identical: split off at verification drops (joins) the half; a depth change gives the same bits; a rows or temperature mismatch drops it and both halves run |

## 4. Kernels (e2 and the p / q split)

Reproduced with build.rs's flags for `sample.cu` (`-std=c++17 -O3 -arch=sm_120f -Xcompiler -fPIC -c -include
native/release_trace.cuh`, no `--use_fast_math`), nvcc 13.5, `cuobjdump -sass`, `origin/main` `4de13bf8` (same `sample.cu` as the merge base `1557556d`) against the branch.

| Check | Result |
|---|---|
| The 20 functions of main's `sample.o` | byte-identical SASS on the branch; 8 new instantiations |
| `spec_verify_norm_x<0,0>` and `<1,0>` against `spec_verify_norm` | same multiset of float instructions (opcode, rounding and FTZ modifiers, constants, negations: 267 each); only the schedule differs |
| Prefetch 8 / 16 | float-instruction counts grow by exactly 8 / 16 copies of the per-entry block (`FCHK` + IEEE division slow path, two `MUFU.EX2`, the `max_sum` FFMA): same arithmetic per entry, same `max_sum` order in source |
| Registers (`-Xptxas -v`) | plain 30; depth 0: 29; depth 8: 35–37; depth 16: 39–40; 0 spills everywhere. Blocks are one warp, so occupancy is grid-bound, not register-bound |
| Bonus row | p-only and q-only kernels store `{-inf, 0}` for rows ≥ `rows_q` in their own half, as `spec_verify_norm` does for both |

The CPU models in `src/spec_verify_split/tests.rs` check the index walk and the warp-state layout; the compiled
arithmetic is checked by the SASS comparison above and, on the GPU, by `spec_verify_split_kernel`.

## 5. Flags, registration and records

| Item | Status |
|---|---|
| `/admin/flags` | both registered (`FLAGS` 91), strict validators sharing the boot parse; values outside 0/1 and 0/8/16 refused with the store's 400 text (tests in `runtime_flags/tests.rs`); the native side refuses other depths too |
| CONFIGURATION.md, override.yml, `gen_override.py` EXTRA, tp2-prefill pass-through, API.md counters | present and consistent |
| Plan | arms and gates sane: promotion −0.08 ms per step at both seeds with identical text; skip if the step-1 trace shows the normaliser < 0.12 ms; G3 equalities hold by construction (hoisted = split rounds on `H` / `B`) |
| Note §6, ledger item 2, notes index | truthful (SASS claim reproduced); index regenerated with this note |
| Names | no `DS4_` literals added; no rotation-tool mentions |

## 6. Tests

| Suite | Head | Result |
|---|---|---|
| `cargo test --release --locked --features recipe-prefill,flashinfer-prefill` (host lock, no model container) | `bc7c52b4` (feature head + fixes) | 764 + 6 + 14 passed, 0 failed (122 + 1 ignored GPU tests); 763 of them are the author's, + the F1 test |
| `python3 -m unittest discover -s tests` | same | 371 OK (5 skipped) |
| Docs checks (`check_links`, `check_names`, `gen_configuration --check`, `gen_notes_index --check`) | same | clean |

No GPU run.

## 7. GPU gates (unchanged, in order)

1. `tools/test_gpu.sh spec_verify_split_kernel -- --nocapture`: 0 mismatches over all arms; refusals and the single join.
2. `cuda_spec_sampling_verify_split_matches` with production.env exported (split 64, the production decode path):
   every arm's committed tokens equal the control's; `verify_hoist_declined` = 0.
3. The held bracket of the plan: G1–G4, promotion at −0.08 ms per step at both seeds.
