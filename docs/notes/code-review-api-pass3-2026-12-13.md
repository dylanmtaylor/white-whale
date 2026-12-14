<!-- status: record
conclusion: Third read-only review of the HTTP API, liveness, shutdown and boot check on main 804fea32 (CPU only; cargo test 888 + 6 + 17 + 9 passed). Every pass-2 fix (N1 write and drain deadlines, N2 boot-time PARSED checks, N3 hard exit, L1 compose pass-through) does what its fix status claims, and the hand-composed hard-exit arm is correct: bounded host-only flush, then stdout/stderr flush and _exit(1); no path returns into main with a busy inference thread on the fault exit. Two new medium findings, no high: the graceful stop joins the inference thread without a bound and never runs the host-only prefix flush, so a stop of a stuck engine runs to Docker's SIGKILL; and an inference thread that blocks without a CUDA error is never reported down (no progress watchdog), so /health stays 200 and restart: always never fires. Seven Lows noted. No fixes made. Status 2026-12-13: Q1, Q2 and the L1 doc correction fixed on branch fix/api-pass3 (section 5); WW_STEP_HANG_S default 300 s.
link: code-review-api-pass2-2026-12-13.md
-->
# Code review, pass 3: HTTP API, liveness and server after the pass-2 fixes

A third read-only review of the API layer, for whoever fixes the API layer next. It checks the pass-2 fixes on the
merged `main`, then the places where the new stop, fault and boot mechanisms meet. Nothing in the code was changed.

- Earlier passes: [pass 1](code-review-api-2026-12-13.md), [pass 2](code-review-api-pass2-2026-12-13.md) (N1–N3 and
  the fix status in its section 5), [liveness review](api-liveness-2026-12-13-review.md),
  [semantics review](api-semantics-2026-12-13-review.md).
- Base: `main` `804fea32`. Scope: `src/api.rs`, `src/api/*`, `src/cuda_fault.rs`, `src/main.rs` (boot order),
  `src/chat.rs` (wire parsing), `src/env_registry.rs`, `tools/ww` (status, down), `compose.yml`.
- Tests run (2026-12-13, CPU): `cargo test --release --locked --features recipe-prefill,flashinfer-prefill` through
  `tools/ww_build.sh`: 888 passed, 130 ignored; 6; 17 (1 ignored); 9. Every pass-2 fix test is among them.
- Labels: **verified** = the path was traced in the code; **suspected** = the mechanism was traced, its frequency was
  not measured.

## 1. Pass-2 fixes: verification

| Id | Claimed (pass 2, section 5) | Holds | Evidence |
|---|---|---|---|
| N1 write deadline | A write pending `WW_HTTP_WRITE_TIMEOUT_S` (60 s) closes the connection, in flight or not; `http.closed_write_stalled` | Yes | `Conn::wrote` starts the clock on `Pending` once and clears it on any `Ready` (`src/api/http_server.rs:249-256`); both `poll_write` and `poll_write_vectored` record (`:311-331`); `expired` checks the stall before the in-flight early return (`:260-268`) |
| N1 slow consumer | Progress restarts the clock | Yes | Every accepted byte returns `Ready` and clears `write_pending_since`. A 2 MB JSON to a slow link is cut only if the socket accepts nothing for 60 s. `poll_flush` and `poll_shutdown` are untracked; both are immediate on a `TcpStream` |
| N1 drain deadline | `WW_SHUTDOWN_DRAIN_S` (120 s), then the remaining connections close (`http.closed_at_shutdown`), router released, worker joined, exit 0 | Yes, with [Q1](#q1-the-graceful-stop-joins-the-inference-thread-without-a-bound) | `shutdown::drain` (`src/api/shutdown.rs:57-92`) called at `src/api.rs:1687`; `force` sends `Stop::Close` (`src/api/http_server.rs:487`), each connection breaks and counts `Shutdown` (`:569`); `gate.release()` (`src/api.rs:1690`); the join at `:1729` has no bound |
| N1 second signal | A second SIGTERM or SIGINT shortens the rest to 5 s | Yes | `again` re-arms on `terminate` / `interrupt` (`src/api.rs:1681-1686`); the deadline becomes `min(deadline, now + 5 s)`, also with no deadline (`src/api/shutdown.rs:76-80`) |
| N2 | Serve-time settings fail the boot before the load; one parse per reader | Yes | `PARSED` (`src/env_registry.rs:244-338`) runs the readers' own functions (`src/api/boot_env.rs`: `Limits::from_lookup`, `PrefixWait::parse`, `parse_fault_exit`, `parse_drain`, `swap::parse_budget`, `HttpLimits::from_lookup`); `verdict` adds them (`:378`); `check_boot` runs at `src/main.rs:223`, before the bind (`:246`) and `Model::open` (`:252`) |
| N2 reverse test | Every `kind = "int"` setting has a boot check or one of 9 listed exemptions | Yes | `INT_NO_BOOT_CHECK` has 9 names (`src/env_registry/tests.rs:850-860`); `every_integer_setting_is_checked_before_the_load` also asserts `serve`, the scheduler, `live`, `liveness`, `shutdown` and `swap` read none of them (`:899-912`) |
| N3 + prefix pass-2 N2 (hand-composed) | Busy after `FLUSH_WAIT`: host-only flush (≤ 20 s), log, flush stdout and stderr, `_exit(1)` | Yes | `wait_for_worker` (`src/api.rs:1703`); `flush_process(PERSIST_FLUSH_WAIT)` (`:1712`), bounded by `wait_timeout` on the pool's condvar (`src/prefix_persist.rs:446-454`); `hard_exit(1)` (`src/api.rs:1722`) flushes both streams, then `_exit` (`src/api/shutdown.rs:120-125`). The `Join` arm returns only after `worker.join()`. Corner: [Lows](#4-noted-low) L1, L2 |
| L1 | `compose.yml` passes `WW_FAULT_EXIT_SECONDS` and the two new names | Yes | `compose.yml:32`, `:35`, `:38` |

The merge regressed nothing found: the F1 decision (`down_at_stop` read before `stopping`, `src/api.rs:1671-1672`),
the fault-path `DRAIN` (`:1676`), the gate handoff and the starting answers are unchanged.

## 2. New findings

| Id | Severity | Finding | File:line | Trigger | Label |
|---|---|---|---|---|---|
| Q1 | Medium | The graceful stop joins the inference thread without a bound and never runs the host-only prefix flush: a stop of a stuck engine runs to Docker's SIGKILL, and the parked and pending persists are lost | `src/api.rs:1701`, `:1729-1731` | `ww down` / `model-cli switch` / harness stop while the inference thread is blocked in the driver, or a fault during the drain | verified (code path); suspected (frequency) |
| Q2 | Medium | An inference thread that blocks without returning a CUDA error is never marked down: `/health` stays 200, the queue fills with 429s, and `restart: always` never fires | `src/api/scheduler.rs:895`, `:1277`, `:1293`; `src/api.rs:1647` | A kernel or copy that never completes (spin on a flag the peer never sets, a wedged device) | verified (code path); suspected (frequency) |

No new High: both need a stuck device; Q1 costs one stop's flush and up to 4 min, Q2 an unattended outage.

## 3. Medium findings

### Q1. The graceful stop joins the inference thread without a bound

**Failing scenario.**

1. The inference thread blocks in the driver (a hung kernel). Per [Q2](#q2-a-hang-without-a-cuda-error-is-never-reported-down)
   nothing marks the engine down, so the operator stops it: `ww down`, `model-cli switch`, or the harness's
   `stop_production` (`docker stop -t 240` / `compose down --timeout 240`).
2. SIGTERM: `down_at_stop` is `None` (`src/api.rs:1671`), so the stop takes the graceful arm. The stuck request's
   connection is in flight, so the drain runs its full 120 s, then closes it.
3. `exit_result` is `Ok` (`:1701`), so the bounded fault wait is skipped. `worker.join()` (`:1729`) waits forever.
4. Docker sends SIGKILL at 240 s. `flush_process` never ran, so the tier's parked (deferred) and pending persists are
   lost, and every stop of a stuck engine takes the full grace.

The same arm is taken when the engine goes down during the drain (a sticky fault after the first signal):
`down_at_stop` was read before the fault. A thread that returns from the fault leaves through the queue close and is
joined (no loss); only a thread that stays blocked hits step 3.

**Evidence.** The fault arm bounds the same join (`wait_for_worker`, `flush_process`, `hard_exit`, `:1703-1722`); the
graceful arm has no counterpart. API.md "Health" states for a stop that "the inference thread is joined (the prefix
tier flushes)", without the stuck case.

**Suggested fix (bounded).** After the drain in the graceful arm, run the same decision as the fault arm with a stop
budget (for example 60 s, so 120 s drain + 5 s close + 60 s + 20 s flush stays below the 240 s grace):

- `wait_for_worker(.., STOP_JOIN_WAIT, ..)`; on `Join`, join and return as today;
- on `HardExit`: `runtime.shutdown_timeout(5 s)`, `flush_process(PERSIST_FLUSH_WAIT)`, the log line, then
  `hard_exit(0)` (a stop stays exit 0, as F1 requires).

**Test to add.** A `shutdown::tests` case over the stop sequence without a model: a worker thread that blocks on a
channel, drain 200 ms, join wait 200 ms; expect the `HardExit` decision for the stop arm with exit status 0 (the exit
call behind the same seam as `a_busy_worker_after_the_fault_wait_chooses_the_hard_exit`).

### Q2. A hang without a CUDA error is never reported down

**Failing scenario.**

1. A step blocks inside the driver and never returns: a kernel that spins on a flag the peer never sets, a copy on a
   wedged link, a device that stops answering. Hop fusion has its own timeout (`WW_HOP_FUSION_TIMEOUT_MS`), but a
   synchronising call with no device-side timeout waits forever on a headless compute card.
2. Every `mark_down` site runs on the inference thread after a call returned: the fault check (`src/api/scheduler.rs:895`),
   the panic handler (`:1277`), the sticky probe after a failed call (`:1293`), the thread's exit (`src/api.rs:1647`).
   None runs while the thread is blocked.
3. `/health` answers 200, the Compose healthcheck passes, `ww status` reports serving. New requests fill the queue and
   get 429 `inference queue is full`; a non-streaming request already queued waits on its reply without a deadline;
   streams send keep-alive pings, so their clients do not time out either.
4. `WW_FAULT_EXIT_SECONDS` never starts, so `restart: always` never restarts the engine. It stays wedged until
   someone stops it, and that stop then hits [Q1](#q1-the-graceful-stop-joins-the-inference-thread-without-a-bound).

**Evidence.** Verified: `liveness` changes only through `mark_down`, and no timer in `serve` or the scheduler watches
step progress (`grep` for a step deadline or watchdog in `src/` finds none). Suspected: how often a step blocks
without an error on this host. The spin-based `WW_DECODE_FUSE=hop` waits make it plausible; not measured.

**Suggested fix (bounded).** A progress watchdog in `serve`:

- the scheduler stores the start of each engine call in an `AtomicU64` (0 between calls; warm-up excluded);
- a task beside `fault_shutdown` checks it once a second and calls `mark_down("inference step running for N s")` when a
  call exceeds `WW_STEP_HANG_S` (new, boot-checked through `PARSED`; default well above the longest legitimate
  call, to be measured on the 1M-token prefill and the largest restore; 0 = off);
- the existing fault exit then takes the `HardExit` arm (the thread is busy), so the prefix tier gets its host-only
  flush and Docker restarts the engine.

**Test to add.** A scheduler test with a `TestEngine` whose step blocks on a channel: with a 200 ms limit,
`liveness` turns down with the watchdog's reason, `/health` answers 503 `down`, and the fault exit chooses
`HardExit`. A second case: a step that takes 150 ms of a 200 ms limit never marks down.

## 4. Noted (Low)

| Id | Note |
|---|---|
| L1 | API.md "Health" still says the busy fault exit loses its pending prefix persists; since the merge `flush_process` writes them for up to 20 s first. The exit also logs "still busy" twice (`stuck_flush_line`, then the `_exit` line, `src/api.rs:1713-1721`) |
| L2 | `drain_shared` falls back to `work_inline` with no deadline when no worker thread can be spawned (`src/prefix_persist.rs:442-445`), so in that corner the busy fault exit is not bounded by `PERSIST_FLUSH_WAIT` |
| L3 | `WW_TOKENIZER=fast\|parallel` with an unsupported `tokenizer.json` fails after `Model::open` (`crate::tokenizer_mode::build`, `src/api.rs:1580`), although the tokenizer is loaded before the load (`src/main.rs:249-250`). API.md "any serving setting read after the load fails the boot before the model loads" overstates it |
| L4 | The benchmark session scripts stop `white-whale-bench` with `docker stop -t 120`, equal to the drain default: a stalled client there means SIGKILL at the drain's end and no flush (bench tier only). `ww down --timeout S` below the drain plus the join has the same effect and is not warned about |
| L5 | The 5 s second-signal rule never fires under `docker stop` / `compose down` (one SIGTERM, then SIGKILL); it serves only an interactive second Ctrl-C or `docker kill -s TERM`. Consistent with the 240 s stops in `tools/ww` and `benchmarks/harness/lib.sh`; documentation only |
| L6 | After a `Drained::Abandoned` drain the graceful arm joins while connection tasks may still hold router clones (the queue's senders); reaching `Abandoned` needs a connection task that does not yield for 5 s after `Stop::Close`, not found in the code |
| L7 | The graceful arm drops the Tokio runtime after the join; `Runtime::drop` waits without a bound for blocking tasks, among them the `/metrics` GPU sample (`spawn_blocking(live::gpus)`, `src/api.rs:1365`), which can block on a wedged device. Folds into Q1's fix if the stop arm uses `shutdown_timeout` |

Checked and sound:

| Area | Result |
|---|---|
| Boot-env failure | `check_boot` runs before `select_cards` and the bind (`src/main.rs:223`), so a refused value binds nothing and exits 1. A failure after the bind (tokenizer, `Model::open`) drops `Startup`: the runtime cancels the gate task and closes the listener; `init: true` reaps |
| Runtime flags vs `PARSED` | No `PARSED` name, nor any name a `PARSED` check reads, is a runtime flag. Serve-time flags (`WW_AGENT_TEXT_CACHE_MIB`, `WW_TOKENIZER`, `WW_THINK_STYLE`, `WW_THINKING_TEMPERATURE`) are validated at boot and by `/admin/flags` through the same `Flag::valid`, which wraps the reader's parse |
| Fault during the fault wait | No signal is listened to after the fault select; the fault path is bounded at about 95 s (30 s grace, 10 s `DRAIN`, 5 s runtime stop, 30 s `FLUSH_WAIT`, 20 s flush), below the 240 s grace |
| Signal during the fault grace | Takes the drain arm; `down_at_stop` is set, so the bounded fault exit follows (about 180 s worst case) |
| `unwrap` / `expect` from input | None reachable on request paths: the `messages` unwrap (`src/api.rs:473`) follows a checked `as_array`; stops are non-empty and ≤ 1024 bytes (`:572-575`); `Parser::push` slices only at char boundaries (`partial_marker_len` walks `char_indices`, `src/chat.rs:996-1003`); the remaining ones are internal invariants (`src/api/scheduler.rs`) or the never-closed slot semaphore |

## 5. Status 2026-12-13: Q1, Q2 and L1 fixed (branch `fix/api-pass3`)

Appended record; the findings above are unchanged. Not merged when written. L2–L7 are out of scope; L7 is covered
in passing by Q1's bounded runtime stop.

| Id | Status | Change |
|---|---|---|
| Q1 | fixed | The stop and the fault exit share one bounded end (`shutdown::finish_worker`, `api::end_inference_thread`): wait up to `FLUSH_WAIT` (30 s) for the inference thread; still busy: host-only prefix flush (`flush_process`, ≤ 20 s), then `_exit` with 0 for a stop, 1 for a fault; else join |
| Q1 | fixed | The exit is decided by the engine state read after the drain, so a fault that begins during a stop's drain takes the fault arm (exit 1). The worker's own exit after the stop began is still no fault (`stopping`, F1) |
| Q2 | fixed | Step watchdog `WW_STEP_HANG_S` (default 300 s, 0 = off, boot-checked through `PARSED`): with a request admitted or queued and no engine call returning for that long, the engine goes down with `step hang: ...`. Then the existing fault path: `/health` 503, admissions refused, the exit after `WW_FAULT_EXIT_SECONDS` |
| L1 | fixed | API.md "Health" describes the 20 s host-only flush before the busy exit; the exit logs "still busy" once (`stuck_flush_line` names the exit, the `_exit` line does not repeat it) |

### Q1 fixed: the bounded stop

- Stop timeline at the defaults: 120 s drain, 5 s close, 30 s wait, 20 s flush = 175 s, below the 240 s grace.
- The stuck stop logs `stop with a stuck inference thread: inference thread still busy after 30 s; ...`, then
  `stop with a stuck inference thread: exiting at once with status 0, without exit handlers or CUDA teardown`.
- A healthy stop joins as before, then stops the Tokio runtime with a 5 s bound (L7).
- A thread that ends during the host-only flush is joined, not hard-exited (`finish_worker` checks again).

### Q2 fixed: the step watchdog

Mechanism (`src/step_watch.rs`, `liveness::step_watchdog`):

- **Pending since:** set by the handler when it queues a job and by the scheduler while it holds one; cleared when
  the scheduler holds nothing, before it reads the queue.
- **Last step:** stamped when an engine call returns (`step`, an admission's `start`, a `resume`).
- **Pauses:** a decode-graph recording (`decode_graph::record`) pauses the count; the gap restarts at its end.
  Capture time was never measured (`docs/notes/decode-graph-50k-2026-12-12-review.md` M1: "unmeasured"), and a
  recording executes nothing on the GPU, so the pause costs no detection of a device hang.
- **Tick:** a task on the serving runtime (no new thread), once a second, started after warm-up; it ends once the
  engine is down. Gap = `now - max(pending since, last step, last pause end)`.
- **Not runtime-switchable:** runtime flags are adopted by the inference thread between engine calls, the thread the
  watchdog watches; a stuck engine could never adopt a change. Boot-only, read once by `serve`.
- `/metrics`: `step_hang_s` (0 = off), `last_step_age_s` (null before the first call), `step_stall_s` (the gap
  counted now).

Derivation of the default. The watchdog measures the gap between two engine-call completions, so the bound must
exceed the longest single legitimate call, not the longest request:

| Gap (one engine call) | Longest measured | Source |
|---|---|---|
| One step, six ~404k cold prompts (one 12,288-row chunk per session per step) | 8.39 s (p50 5.34 s) | `benchmarks/results/agents/session-r-20261213/PB/metrics-prime.json` `step_time_ms.max`; the largest of the repository's `/metrics` samples |
| One prompt chunk at 320–384k | 1.135 s per chunk (six per step ≈ 6.8 s) | [prefill profile](prefill-profile-2026-12-08.md), position table |
| Six chunks at 524k | ≈ 7.4 s (estimate from `876 ms + 0.688 ms per 1k`; not measured) | same note |
| Cold 505k prompt | 41.45 s TTFT, over about 42 steps (~1 s each) | [BENCHMARKS.md](../../BENCHMARKS.md) |
| Synchronous disk prefix restore in `start` | 0.42–0.51 s per 722.8 MB | [context restore 400k](context-restore-400k-2026-12-13.md) |
| O_DIRECT disk read (`WW_PREFIX_RESTORE_DIRECT`, killed arm) | up to 58 s; the synchronous fallback would run it on the scheduler thread | [session AB](../../benchmarks/reports/session-ab-20261213.md) |
| Own-output replay step | 1.25 s (12,288 rows at 37–49k) | [session N](../../benchmarks/reports/session-n-20261212.md) |
| Live `resume` from the disk swap tier | ≤ 1.98 s wall | `benchmarks/reports/workstation-history.md`, `benchmarks/results/context/kv-restore-summary.json` |
| DSpark restore / lookup read | ≤ 6.1 ms / 11.6 ms | `kv-restore-summary.json` |
| First prompt chunk after boot | ~2.0 s before `WW_WARMUP` (now warmed at boot) | [FINDINGS.md](../../FINDINGS.md) |
| Historical TP2 peer stall (chunk 16384, superseded) | 17.94 s | [ledger](../../benchmarks/experiment-ledger.md), chunk 8,192 vs 16,384 row |
| Hop fusion spin bound | 10 s, then the step fails | `WW_HOP_FUSION_TIMEOUT_MS`, [CONFIGURATION.md](../../CONFIGURATION.md) |
| Decode-graph recording | not measured; paused | above |
| `suspend` (~900 MB `write_all` + `sync_data`) | not measured; a separate call between steps | `src/swap.rs` |

- Largest legitimate gap: 58 s (the killed O_DIRECT arm); production's largest is 8.39 s.
- Default 300 s: 5.2x the 58 s outlier, 36x production's largest step, 17x the historical 17.94 s stall.
- The harness's hang watchdog uses the same 300 s (`benchmarks/harness/hang/hang_watchdog.sh`: `POLL=30` x
  `STILL=10`, inherited from the r3-kernels watchdog without a stated reason); the table above now justifies it.
- Its one recorded real hang (GX3, 2026-12-06, `benchmarks/results/agents/r3-kernels-20261206/HANG-GX3`) stalled
  with `active=1` and no Xid; it was detected after about 5 min. Every Xid on record failed fast with a CUDA error.
- Detection to restart at the defaults: 300 s + 30 s grace + 10 s drain + 30 s wait + 20 s flush ≈ 6.5 min.

Tests (CPU, no model):

| Finding | Test |
|---|---|
| Q1 | `api::liveness_tests::a_stop_with_a_stuck_inference_thread_hard_exits_with_status_0`: a step hook blocks the worker; after the stop the decision is `HardExit(0)` within the 300 ms test bound, the flush runs once |
| Q1 | `a_stop_with_a_healthy_inference_thread_joins_with_status_0`: join, no flush, status 0 |
| Q1 | `a_fault_during_the_drain_takes_the_fault_exit`: a step panics while `shutdown::drain` waits; the state after the drain gives status 1 and the panicked worker is joined |
| Q2 | `a_stalled_step_with_pending_work_marks_the_engine_down_at_the_bound`: 300 ms bound; `/health` 503 `step hang`, intake 503, `/metrics` `step_hang_s`, `last_step_age_s`, `step_stall_s`; the fault exit then chooses `HardExit(1)` |
| Q2 | `idle_time_and_slow_steps_never_trip_the_watchdog`: four idle bounds, then 120 ms steps under a 250 ms bound |
| Q2 | `a_capture_pause_suspends_the_step_watchdog`, `step_watch::tests::*` (parse, gap, pause), `env_registry::tests::serve_settings_fail_before_the_load` (`WW_STEP_HANG_S=10m`) |

- Failing first: with the watchdog's `mark_down` and the stuck-arm flush disabled, the stuck-stop, stalled-step and
  pause tests fail (3 of 20 `liveness_tests`).
- `cargo test --release --locked --features recipe-prefill,flashinfer-prefill --no-fail-fast` (2026-12-13, CPU):
  895 passed, 1 failed, 130 ignored; 6; 17 (1 ignored); 9. The one failure,
  `env_registry::tests::unknown_names_are_reported`, fails on `main` `c6f94dd7` too: `WW_TURN_IDLE_RESTORE_S`
  (`benchmarks/harness/turn_ttft.sh`) is missing from `EXTERNAL`; not touched here.
- Python suite: 456 tests, OK (5 skipped).
- Limit: the fault-during-drain test exercises the order (state read after the drain), not `serve` itself, which needs
  a model.

## 6. GPU check (appended 2026-12-13, [session AD](../../benchmarks/reports/session-ad-20261213.md))

On `white-whale:4c1fe9e`: `/metrics` `step_hang_s` 300, `step_stall_s` 0.0 and `last_step_age_s` present in every
boot; the watchdog never fired across the session's workloads (six cold 404k prompts per step, 401k essays, a stalled
reader, forced-eviction stress). A graceful stop took 10 s (exit 0) twice, well inside the bounded 175 s.
