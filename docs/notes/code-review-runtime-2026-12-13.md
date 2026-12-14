<!-- status: record
conclusion: Read-only CPU review of the Rust side of the GPU runtime (main adeeecf6). No memory-safety defect found on the production path: async host copies, stream-ordered frees, arena v2 give-back, slot lifetime and peer copies are fenced, and the arena v2 allow-list covers the side-stream readers. Two Medium findings: the hop-fusion step check runs before the last pollers of the step can report a timeout (a timed-out step is committed), and a panic on the inference thread leaves the server up with /health 200 while every request fails. One suspected Medium (no sticky CUDA error latch) and nine Low.
-->
# Code review: GPU runtime, Rust side, 2026-12-13

Read-only review of the Rust side of the GPU runtime for whoever fixes or schedules the findings. CPU only: nothing was
built or run, so every finding is "verified by reading" or "suspected", never reproduced.

## 1. Scope and method

- Base: `origin/main` at `adeeecf6`. Production settings judged against
  [deploy/profiles/tp2-prefill.yml](../../deploy/profiles/tp2-prefill.yml).
- Files: `src/runtime.rs`, `src/runtime_lanes.rs`, `src/model.rs`, `src/batch.rs`, `src/moe.rs` and `src/moe/*`,
  `src/dense_contexts.rs`, `src/parallel_dense.rs`, `src/hop.rs`, `src/pdl.rs`, `src/decode_graph.rs`,
  `src/decode_arena*.rs`, `src/decode_fuse.rs`, `src/scratch_*.rs`, `src/prompt_lanes*.rs`, `src/engram.rs`,
  `src/draft*.rs`, `src/spec_*`, and the native entry points they call where the Rust contract depends on them.
- Method: grep for `unsafe`, `unwrap`/`expect`, raw pointer casts, `from_raw_parts`, `static mut`, async copies and
  events; then trace one decode step, one prompt chunk and the allocator retirement paths end to end.
- Cap: major issues only, at most 15 findings.

## 2. Findings

| Id | Severity | Finding | File:line | Trigger |
|---|---|---|---|---|
| R1 | Medium | Hop-fusion step check runs before the step's last pollers finish; a timed-out step is committed and the next healthy step fails | `src/model.rs:3950-3955`, `src/hop.rs:636-656` | Production hop fusion; a poller timeout in layer 39's collect or the peer's last waits |
| R2 | Medium | A panic on the inference thread leaves HTTP up, `/health` 200, every request 500 until restart | `src/api.rs:1476-1501`, `src/api.rs:772-783`, `src/api.rs:1381` | Any panic in an engine call |
| R3 | Medium (suspected) | No sticky CUDA error latch: after an illegal address or Xid the scheduler keeps admitting and failing steps | `src/api/scheduler.rs:1077-1088` | A sticky CUDA error |
| R4 | Low | Speculative-sampling verify turns NaN at tiny positive temperatures and commits the drafter's token | `native/sample.cu:765`, `native/sample.cu:797-805`, `src/api.rs:506` | `WW_SPEC_SAMPLING=1`, temperature ~1e-45–1e-37 |
| R5 | Low (perf) | A routed-expert miss can evict an expert the same layer routes to next | `src/moe.rs:2847-2850` | Decode miss at capacity, LFU victim inside the routed set |
| R6 | Low | Router read-back drain is armed after `stage_hidden`; on its error the arena slice returns while the D2H copy may still read it | `src/moe.rs:9375-9380`, `src/moe.rs:9399-9402` | `stage_hidden` error (off in production: needs `WW_PREFILL_COPY_HIDE=1` on decode) |
| R7 | Low (latent) | Scratch preflight evicts with `u64::MAX`, bypassing the current-group protection | `src/moe/scratch_preflight.rs:140` | A ≥ 64 MiB plain allocation between a layer's acquires and its last slot read (none today) |
| R8 | Low | A failed optional promotion fails the whole decode step | `src/moe/dispatch.rs:500`, `src/moe.rs:2519` | Promotion OOM with `WW_RESIDENT_DISPATCH=1` or CPU experts (off in production) |
| R9 | Low (latent) | DSpark ring restore on resume uses `to_device` without `step_outliving` | `src/draft_rotation.rs:142` | `Model::resume` called inside the decode arena scope (not today) |
| R10 | Low (latent) | Prompt pair path lacks the single-chunk `skip_decoder` output guard | `src/prompt_lanes_forward.rs:130`, `src/batch.rs:182-185` | `skip_decoder && last` chunk (unreachable through `skip_replay_chunk`) |
| R11 | Low (perf) | Uncached environment reads every layer of every forward | `src/batch.rs:1048` | Always (estimated tens of µs per step) |
| R12 | Low | `ds_free` (async-transients plain path) leaks the buffer when its fence cannot be recorded | `native/dense.cu:369-376` | `WW_ASYNC_TRANSIENTS=1` and a failed event record (off in production) |

## 3. Medium findings

### 3.1 R1: hop-fusion timeout check runs too early

**Status:** verified by reading; not reproduced.

**Evidence:**

- `decode_group` calls `crate::hop::check_step()` right after `forward_batch` (`src/model.rs:3953`). The comment says
  "the results above were read back, so every poller of the step has run".
- `forward_batch` ends with `head_logits`, which returns device-resident `Logits` (`Full` or, with
  `WW_SPLIT_ARGMAX=1`, `Split`). No host wait follows the last layer. The first read is in `preselect_split`
  (`src/model.rs:3967`) or `finish_decode`, both after the check.
- The last host wait in the forward is layer 39's route read-back. Pollers queued after it (layer 39's collect wait,
  the peer's layer-39 waits) are not covered.
- A poller writes its timeout count only when its spin expires (`native/hop.cu:187-211`), so `check_step` reads 0.

**Failing scenario:**

1. A collect poller in layer 39 spins to its bound (10 s default).
2. `check_step` reads the status page, sees 0 and passes.
3. `finish_decode` blocks on the read-back, then commits and streams tokens computed from stale landing data.
4. The next step's `check_step` sees the counter, fails every session of that healthy step and turns fusion off.

This breaks the promise in [the hop-fusion note §2.3](r4-9-hop-fusion-2026-12-06.md#23-bounded-spin-timeout-and-fallback) that no token of a timed-out
step is committed or streamed.

**Suggested fix (bounded):** call `hop::check_step()` again after the `finish_decode` loop in `decode_group` and turn
that group's `Ok` results into `Err`. The scheduler streams only after `step_batch` returns, so nothing has left the
engine yet. The cost is one more read of the pinned status page.

**Test to add:** a GPU test with `WW_HOP_FUSION_TIMEOUT_MS=1` and a stall injected into layer 39's collect. It asserts
that the stalled step returns `Err` and the next step succeeds on the fallback path. A cheaper unit test: a counter
injection hook between the two checks.

### 3.2 R2: inference thread panic leaves a healthy-looking dead server

**Status:** verified by reading.

**Evidence:**

- The engine runs on the `inference` thread (`src/api.rs:1476-1478`). Its `join` happens only after `axum::serve`
  returns (`src/api.rs:1499-1501`).
- `Cargo.toml` sets no `panic = "abort"` and the code installs no panic hook.
- After the thread unwinds, the job receiver is dropped. Every request gets 500 "inference worker is unavailable"
  (`src/api.rs:777-783`).
- `/health` answers 200 unconditionally (`src/api.rs:1381`), so the compose healthcheck stays green and nothing
  restarts the container.
- A panic while the thread holds the metrics mutex also poisons it; the handlers' `lock().unwrap()` calls then panic
  too.

**Failing scenario:** any panic reachable in an engine call (an index out of range, an `unwrap` on a path a future
change makes reachable). The service stays down, reported healthy, until someone restarts it by hand.

**Suggested fix (bounded):** wrap `schedule` in a guard whose `Drop` (or a `panic::catch_unwind` around it) sets a
`worker_dead` flag. `/health` returns 503 when the flag is set, and the process exits non-zero so the restart policy
recovers it. Alternatively set `panic = "abort"` in the release profile.

**Test to add:** an API test with a fake `BatchEngine` that panics on its first step; assert `/health` turns 503 and
requests get a stable error.

### 3.3 R3: no sticky CUDA error latch (suspected)

**Status:** suspected; the recovery depends on paths not traced to the end.

**Evidence:**

- A failed step reports `Err` per session and the scheduler loop continues (`src/api/scheduler.rs:1077-1088`). No
  code classifies the CUDA error as sticky (illegal address, launch failure, Xid).
- The only process exits on CUDA errors are in the allocator retirement path (`require_retirement`,
  `native/dense.cu`) and the slot-table divergence (`table_divergence_fatal`, `src/moe.rs:3328`). Whether a sticky
  error always reaches one of them soon (for example through a session's KV free) was not verified.

**Failing scenario:** after a sticky error the engine keeps admitting requests and fails each one, while `/health`
stays 200 (R2).

**Suggested fix (bounded):** after a step error, call `cudaGetLastError` on both devices once. On a sticky code, log it,
mark the engine dead (the R2 flag) and exit.

**Test to add:** a unit test of the classification helper over the CUDA error codes; a GPU fault-injection test if the
harness gains one.

## 4. Low findings, short notes

- **R4:** `spec_verify_rows` scales by `s/tp`. At tp below ~1e-37 this overflows to +inf, the max-sum becomes NaN and
  every comparison fails, so the kernel keeps the draft token (`token==INT_MAX` branch). The plain sampler uses
  `s - tp*noise` and stays greedy. Fix: treat temperatures below a floor (1e-6) as greedy at admission. Test: a
  reference test at tp = 1e-40 asserting the greedy target token.
- **R5:** `acquire_routed` acquires the routed experts in order with one `group_start`. A miss on expert A can pick a
  routed expert B that is resident but not yet touched in this group. Output stays correct (fetch split recomputes);
  the cost is an extra slot upload on the critical path. Fix: touch every resident routed key first, then acquire the
  misses (as `dispatch.rs` bookkeeping does). Test: a `DeviceCache` at capacity asserting `uploads == 1`.
- **R6:** move `RouterDrain::arm` directly after `router.start`, in both branches.
- **R7:** pass the open group's start to the preflight eviction, or assert that no group is open.
- **R8:** on promotion OOM, log, count and skip; the expert was already served from host memory. The test
  `published_cpu_job_is_discarded_on_promotion_oom` locks in today's behaviour and needs updating with it.
- **R9:** `rt.step_outliving(|rt| rt.to_device(&ring))`, as `restore` and `observe` already do.
- **R10:** add the `forward_prefill` guard to `forward_prompt_pair`, or `!plan.skip_decoder || !plan.last` to
  `chunk_pairable`.
- **R11:** use the cached flags behind `Runtime::debug_sync` / `trace_act`; build their labels lazily.
- **R12:** on a fence failure the plain pointer is neither queued nor freed. It only matters after a CUDA error, which is
  usually sticky; a synchronous drain and `cudaFree`, as in the `WW_FREE_ALL_DEVICES` branch, would close it.

## 5. Checked and found sound

| Area | Why it holds |
|---|---|
| Host buffers in async copies | Small H2D copies go through the event-guarded pinned ring (`ds_pinned_h2d`); larger ones are synchronous; kernel tables travel as parameters |
| Scratch retirement | Production (`WW_FREE_ALL_DEVICES=1`, `WW_FREE_BATCH=1`) fences every registered stream of both GPUs before a deferred `cudaFree`; pool reissue waits on the reader epoch |
| Arena v2 give-back | Unfenced by design; the boot allow-list and the `/admin/flags` audit refuse every flag whose readers leave the owner's legacy stream (`decode_arena_v2.rs`, `runtime_flags.rs`) |
| Hoisted q normaliser | Joined by the verification or by `Drop` before its buffers return; parked during a graph recording |
| Split selection | Persistent state only on the unregistered copy stream; per-call order through `start`, `peer_done`, `landed` |
| Expert slots | Fork/join events around fetch split, `ds_slot_free` waits for all streams, second table-launch failure is fatal |
| Worker threads | `run_ranks`, `ep_groups` and the Engram prefetch are scoped, joined on every exit, panics mapped to errors |
| Prompt lanes | Every error path leaves, drains, then fails; lane resources are not `Send` |
| Decode graphs (off in production) | Fingerprint covers the scratch and staging epochs; capture failures fall back to eager |
| Size math | `checked_mul` / `try_into` on buffer and kernel sizes; the remaining `as i32` casts are bounded by row limits |

## 6. Test coverage

- No test covers R1, R2 or R3. The existing GPU suite ([tools/test_gpu.sh](../../tools/test_gpu.sh)) checks identity
  and racecheck, not the error and timeout paths.
- R5, R7 and R8 have unit-test homes next to the existing cache tests in `src/moe.rs` and
  `src/moe/dispatch_tests.rs`.

## 7. Status (2026-12-13)

| Id | Status | Change | Tests |
|---|---|---|---|
| R1 | Fixed on `fix/runtime-step-checks` | `decode_group` checks again after the `finish_decode` loop (`hop::StepCheck::Late`) and turns the group's results into the step error; the early check stays for fast failure. Semantics: [decode-fuse review §8](decode-fuse-2026-12-13-review.md#8-timeout-check-placement-addition-2026-12-13) | CPU: `model::tests::hop_timeout_in_a_last_poller_fails_its_own_step`. GPU (not yet run): `model::tests::cuda_hop_late_timeout_fails_its_own_step` with the test hook `ds_hop_test_stall_wait` |

The other findings are unchanged by this branch.

## 8. Status (2026-12-13): R2 and R3 fixed

Fixed on branch `fix/api-liveness` (not merged when written); details in the
[API review status](code-review-api-2026-12-13.md#status-2026-12-13-h1-m1-m6-l4-fixed).

- **R2** (= API review H1): a worker panic marks the engine down; `/health` 503 with the reason, clean errors for
  every held request, exit after `WW_FAULT_EXIT_SECONDS`.
- **R3:** after a step with an engine error the scheduler probes devices 0 and 1 once (`src/cuda_fault.rs`: two
  `cudaGetLastError` calls each; a code from the sticky list, or an error the first call did not reset, latches).
  A latched error marks the engine down with the device, code and CUDA text: in-flight and queued requests get a
  clean error, new requests 503, and the process exits after `WW_FAULT_EXIT_SECONDS`. Tests:
  `cuda_fault::tests::sticky_codes_and_unreset_errors_latch_transient_ones_do_not` (the classification) and
  `api::liveness_tests::a_sticky_cuda_error_marks_the_engine_down` (an injected sticky error in the test engine).
  Not exercised on a GPU.
