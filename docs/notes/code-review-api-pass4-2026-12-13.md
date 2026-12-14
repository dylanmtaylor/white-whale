<!-- status: record
conclusion: Fourth read-only review of the HTTP API, scheduler, liveness, shutdown and the new step watchdog on main 4c1fe9e6 (CPU only; cargo test 896 + 6 + 17 + 9 passed, 0 failed). Every pass-3 fix does what its "fixed" section claims: one bounded end (finish_worker) for stop and fault, exit status read after the drain, 5 s runtime stop after a healthy join, and a step watchdog whose clocks do not trip on queued work behind long prefills, idle replay or decode-graph recordings. One new medium, no high: the engine watchdog fires at the same 300 s as the benchmark harness's hang watchdog, and its fault exit ends a hung bench engine about 65-95 s after the harness starts its hang forensics (host stacks, user-triggered GPU core, cuda-gdb). Four Lows noted. No fixes made.
link: code-review-api-pass3-2026-12-13.md
-->
# Code review, pass 4: HTTP API, shutdown and the step watchdog after the pass-3 fixes

A fourth read-only review of the API layer, for whoever fixes the API layer or the hang harness next. It checks the
pass-3 fixes on the merged `main`, then the step watchdog's clock semantics and its neighbours. Nothing in the code
was changed.

- Earlier passes: [pass 1](code-review-api-2026-12-13.md), [pass 2](code-review-api-pass2-2026-12-13.md),
  [pass 3](code-review-api-pass3-2026-12-13.md) (Q1, Q2 and the fix record in its section 5).
- Base: `main` `4c1fe9e6`. Scope: `src/api.rs` (`serve`, `end_inference_thread`, the handler's queueing),
  `src/api/shutdown.rs`, `src/api/liveness.rs`, `src/api/scheduler.rs`, `src/step_watch.rs`,
  `src/decode_graph.rs` (`record`), `src/env_registry.rs` (`PARSED`, `EXTERNAL`), `compose.yml`,
  `benchmarks/harness/hang/`.
- Tests run (2026-12-13, CPU): `cargo test --release --locked --features recipe-prefill,flashinfer-prefill
  --no-fail-fast` through `tools/ww_build.sh`: 896 passed, 0 failed, 130 ignored; 6; 17 (1 ignored); 9. The
  `unknown_names_are_reported` failure of pass 3 is gone (the `EXTERNAL` entry).
- Labels: **verified** = the path was traced in the code; **suspected** = the mechanism was traced, its effect or
  frequency was not measured.

## 1. Pass-3 fixes: verification

| Claim (pass 3, section 5) | Holds | Evidence |
|---|---|---|
| Stop and fault share one bounded end | Yes | `end_inference_thread` (`src/api.rs:1748-1781`) is called for both arms (`:1736`); it runs `shutdown::finish_worker` (`src/api/shutdown.rs:132-150`) |
| 30 s wait, then a 20 s host-only flush, then a second check | Yes | `FLUSH_WAIT` 30 s, `PERSIST_FLUSH_WAIT` 20 s (`src/api/liveness.rs:20`, `:24`); `finish_worker` calls `flush` once and re-reads `finished()` before deciding (`src/api/shutdown.rs:143-149`) |
| `_exit(0)` for a stop, `_exit(1)` for a fault | Yes | `status = i32::from(down.is_err())` (`src/api.rs:1721`) flows into `Finish::HardExit(status)` and `hard_exit(status)` (`:1773-1779`, `src/api/shutdown.rs:156-161`) |
| Exit decided from the state read after the drain | Yes | `exit_result(fault_liveness.reason() ..)` runs after `runtime.block_on` returned (`src/api.rs:1720`), so a `mark_down` during the drain gives status 1; the worker's own exit after `stopping` (`:1693`) is still no fault (`:1667`) |
| Healthy join, then a 5 s Tokio stop | Yes | The stop arm keeps the runtime (`src/api.rs:1729-1731`) and calls `shutdown_timeout(5 s)` after the join (`:1737-1741`); the fault arm stops it before the wait (`:1727`) |
| Watchdog: 1 s tick on the serving runtime after warm-up | Yes | `model.warm_up` (`src/api.rs:1604`) returns before `tokio::spawn(liveness::step_watchdog(..))` (`:1683`); `step_tick` clamps to 1 s (`src/api/liveness.rs:151-153`); the task ends once the engine is down (`:166-171`) |
| Pending-since clock: handler and scheduler | Yes, with [L1](#4-noted-low) | Handler after `slot.send` (`src/api.rs:858`, `:872`); scheduler clears it when it holds nothing, before it reads the queue (`src/api/scheduler.rs:948`), and sets it while it holds work (`:1048`) |
| Last-step clock: `step`, admission `start`, `resume` | Yes | `watch.stepped()` after `admit` (`src/api/scheduler.rs:1093`, also on a failed admission), after `resume` (`:1135`), after `engine.step` (`:1200`) |
| Decode-graph recording pauses the count | Yes | RAII guard `let _pause = ..pause()` (`src/decode_graph.rs:1114`); `Pause::drop` stamps the end and decrements (`src/step_watch.rs:76-81`), so `?`, `bail!` and unwinding all unpause |
| `WW_STEP_HANG_S` default 300, boot-checked, not runtime | Yes | `DEFAULT_STEP_HANG_S` (`src/step_watch.rs:33`); `PARSED` entry (`src/env_registry.rs:250`, `src/api/boot_env.rs:23-24`); no mention in `src/runtime_flags.rs` |
| `/metrics` fields | Yes | `step_hang_s` set at boot (`src/api.rs:1621`); `last_step_age_s` and `step_stall_s` from `StepWatch::sample` (`:1313-1314`) |
| Compose pass-through | Yes | `compose.yml:41` `WW_STEP_HANG_S: ${WW_STEP_HANG_S:-300}` |
| `EXTERNAL` entry for `WW_TURN_IDLE_RESTORE_S` | Yes | `src/env_registry.rs:186-187`; `unknown_names_are_reported` passes |

### Watchdog clock semantics

| Question | Answer | Evidence |
|---|---|---|
| A request queued behind six cold 404k prefills | No false trip (verified). Pending-since is set at queueing, but the gap is `now - max(pending, last step, pause end)` and every step of the other sessions stamps last-step (≤ 8.39 s per step, the pass-3 table) | `src/step_watch.rs:122-129`; `src/api/scheduler.rs:1200` |
| Own-output idle replay steps | They do not stamp last-step. They run only while the scheduler holds nothing (pending cleared at `:948`); a request queued during one replay step (≤ 1.25 s) is pending for at most that step, then the loop top clears and the intake re-marks it | `src/api/scheduler.rs:946-1048` |
| A prompt-lane prefill on a cold 524k prompt | One `engine.step` runs one chunk per prefilling session (`WW_PROMPT_ORDER=arrival`: one session per step), so the call returns per chunk: ~1.2 s estimated at 524k, ≤ 8.4 s measured with six sessions. Not one call per prompt | `src/model.rs:2870` `step_batch`; pass-3 derivation table |
| First request after boot | `warm_up` is synchronous and finishes before the watchdog starts. The remaining lazy work on the first requests is decode-graph recordings (paused) and a ~2 s first chunk | `src/api.rs:1604`, `:1683` |
| Can a recording pause hide a device hang | No (verified). Capture uses `cudaStreamCaptureModeThreadLocal` (`native/decode_graph.cu:123`), under which a synchronising call fails instead of blocking, so earlier GPU work that hangs surfaces at the next synchronisation after the pause; the gap then counts from the pause end | `native/decode_graph.cu:106-129`, `:137-160` |
| Streams not read (backpressure) | Not ready rows are not stepped, but a stream not read for `WRITE_TIMEOUT` (3 s) is cancelled, so the gap stays far below 300 s | `src/api.rs:249`, `:651-673` |
| Watchdog cost | Per tick: two atomic loads and the liveness `watch` borrow; no metrics mutex (it gets its own `Arc`s, `src/api.rs:1683`). The `/metrics` sample is atomics only | `src/step_watch.rs:122-136`; `src/api/liveness.rs:131-147` |

## 2. New findings

| Id | Severity | Finding | File:line | Trigger | Label |
|---|---|---|---|---|---|
| P1 | Medium | The engine's step watchdog fires at the same 300 s as the harness hang watchdog; its fault exit then ends the hung bench engine about 65–95 s after the harness began its forensics (host stacks, user-triggered GPU core with a 180 s wait, cuda-gdb), and `engine down: step hang` is not among the harness's fault patterns | `src/step_watch.rs:33`; `src/api/liveness.rs:20-24`; `benchmarks/harness/hang/hang_watchdog.sh:22`, `:47-69`; `benchmarks/harness/confidence_trace_boot.sh:89` | A silent hang (the GX3 class) in a bench session with `WATCHDOG=1` or `CORES=1` | verified (timeline); suspected (core loss: core generation time not measured) |

No High. No other Medium: every other path checked ends bounded and with the right status.

## 3. Medium findings

### P1. The engine watchdog races the harness's hang forensics

**Failing scenario.**

1. A bench boot (`white-whale-bench`, `restart: "no"`, `benchmarks/harness/override.yml:5`) runs with the harness
   hang watchdog (`warm_bracket.sh` `WATCHDOG=1`, `confidence_trace_boot.sh`, `clear_mode3_hang.sh`) and a
   user-triggered GPU core armed (`core-compose.yml:12-13`). Neither the harness nor `production.env` sets
   `WW_STEP_HANG_S` or `WW_FAULT_EXIT_SECONDS`, so both defaults apply.
2. The inference thread blocks without a CUDA error at time 0.
3. Engine: at 300 s the step watchdog marks the engine down. `fault_shutdown` waits 30 s, then `DRAIN` 10 s, the
   runtime stop 5 s, `FLUSH_WAIT` 30 s and the 20 s flush: `_exit(1)` at about 395 s.
4. Harness: `hang_watchdog.sh` polls every 30 s and needs 10 unchanged polls with `active > 0`, so it fires at
   300–330 s. It then dumps host stacks (2 samples, 5 s apart), writes the core pipe and waits up to `CORE_WAIT`
   (180 s) for the GPU core, then runs cuda-gdb on it.
5. The process exits 65–95 s into that sequence. A GPU core still being written is cut off; the forensics of the
   one recorded silent hang (GX3, `benchmarks/results/agents/r3-kernels-20261206/HANG-GX3`) depended on these steps.

**Evidence.**

- Verified: the timeline above from `src/api.rs:1685-1727`, `src/api/liveness.rs:20-24` and
  `benchmarks/harness/hang/hang_watchdog.sh:22`, `:47-69`.
- Verified: the pass-3 note cites the harness's 300 s as support for the default, without the interaction.
- Verified: `confidence_trace_boot.sh:89` `faulted()` greps for Xid and CUDA error lines, not `engine down`; a
  session that misses the `HANG-` file sees only a dead container.
- Suspected: whether a user-triggered core of a 2-GPU process finishes in 65–95 s (`skip_global_memory` shrinks it;
  not measured).

**Suggested fix (bounded).**

- Harness boots that arm the hang watchdog or cores set `WW_FAULT_EXIT_SECONDS=0` (report only), so the engine
  marks itself down and stays up for the forensics; the harness already stops the container at the end.
- `hang_watchdog.sh` also fires on `/health` 503 with `step hang` (or on `/metrics` `step_stall_s`), which starts
  the forensics at the engine's own verdict instead of 0–30 s later.
- Add `engine down:` to the fault patterns of the drivers that grep the log (`confidence_trace_boot.sh:89`,
  `turn_ttft.sh` `fault()`).

**Test to add.** A harness unit test (the Python suite) that renders a hang-watch boot's environment and asserts
`WW_FAULT_EXIT_SECONDS=0`, and a `hang_watchdog.sh` dry run against a mocked `/health` 503 `step hang` that writes
`HANG-<label>` on the first poll.

## 4. Noted (Low)

| Id | Note |
|---|---|
| L1 | The handler marks pending *after* `slot.send` (`src/api.rs:857-858`, `:871-872`). If its Tokio worker is descheduled between the two lines for longer than the whole request (admission, one step, finish) plus every following idle tick, the stamp lands on an idle scheduler blocked in `jobs.recv()` (`src/api/scheduler.rs:1028-1034`, no tier work) and nothing clears it: a false `step hang` 300 s later. Needs a multi-ms preemption at that exact point; not observed. Calling `pending()` before `send` closes it: the scheduler's `idle()` then always follows the stamp of a job it has not yet received |
| L2 | A healthy stop is now bounded at 30 s + 20 s after the drain, where it used to have the rest of the 240 s grace. An engine drop that takes longer (CUDA teardown and pinned host frees after the prefix tier's own flush) ends with `_exit(0)` and the log line `stop with a stuck inference thread` although nothing was stuck; prefix writes still pending after the 20 s flush are lost. The drop time of a production engine was never measured: check the next roll's log for that line |
| L3 | No test flags a stale `EXTERNAL` entry: `unknown_names_are_reported` (`src/env_registry/tests.rs:796-821`) only checks that names used by the harness and tools are known. When ops-pass3 removes `WW_TURN_IDLE_RESTORE_S` from `turn_ttft.sh`, the entry (`src/env_registry.rs:186-187`) and `[harness.WW_TURN_IDLE_RESTORE_S]` (`tools/configuration.toml:520`, rendered into CONFIGURATION.md) stay silently. The `[harness]` table is also not consulted by `is_known`, which is why the name needed both entries |
| L4 | `WW_FAULT_EXIT_SECONDS=0` with the watchdog on reports a hang but never exits, and `docker stop` then takes the stuck stop arm (exit 0 after the 50 s bound): correct, but API.md "Health" does not say that `0` also disables the restart after a step hang |

Checked and sound:

| Area | Result |
|---|---|
| Fault marked during a stop's drain | Status 1 (state read after the drain). A fault marked after that read (during the 30 s wait) keeps status 0; under `docker stop` or `compose down` the exit code does not change the restart decision (a manual stop) |
| Watchdog trips during a stop of a stuck engine | Possible when the hang began ≥ 180 s before the stop; status 1, same bounded end, no restart (manual stop) |
| `Drained::Abandoned` (pass 3 L6) | Now bounded: a worker held by a leftover router clone ends through `finish_worker` after 30 s + 20 s instead of SIGKILL |
| Docker healthcheck | `/health` 503 marks the container unhealthy after 3 x 15 s; Docker does not restart on unhealthy, so the restart comes only from the exit, as designed |
| Harness `restore_at_exit` | Reads the production container's state, not the process, so `_exit(0)` / `_exit(1)` change nothing there |
| Concurrent host-only flush and the engine drop's own flush | `flush_process` and `Persister::finish` share one locked job queue (`src/prefix_persist.rs:416-462`); no job runs twice |
| `WW_STEP_HANG_S` vs runtime flags | Boot-only by design; no runtime flag adoption is expensive enough to approach the bound (cells and native toggles) |

## 5. Status 2026-12-13: P1 and L4 fixed (branch `fix/api-pass4`)

Harness and docs only; no engine change, no GPU run. The fix follows the bounded suggestion in [P1](#p1-the-engine-watchdog-races-the-harnesss-hang-forensics).

| Part | Change |
|---|---|
| Hang-capture boots keep the engine up | `lib.sh` `HANG_CAPTURE_ENV` = `WW_FAULT_EXIT_SECONDS=0`. `warm_bracket.sh` adds it to `SESSION_ENV` when `WATCHDOG=1` or `CORES=1` (both defaults; `BOOT_ENV` can override it), `confidence_trace_boot.sh` passes it to `server_up` (the `.env` dump warns when it is missing), `clear_mode3_hang.sh` puts it in every arm |
| The engine's verdict starts the capture | `hang/hang_watchdog.sh` reads `GET /health` before `/metrics` on every poll. A 503 with `status` `down` (any reason, step hang included) fires the capture with the line `engine down: <reason> (GET /health 503)` in `HANG-<label>`. The capture is one function shared with the silence rule, and the loop ends after it, so a run captures once. `starting` never fires |
| Fault greps | `lib.sh` `FATAL_RE` (new, used by `confidence_trace_boot.sh`) and `warm_bracket.py` `FATAL` (also `prefix_grid.py scan`, hence `turn_ttft.sh`) include `engine down:` and `step hang:` |
| L4 | API.md "Health" and the `WW_FAULT_EXIT_SECONDS` entry (CONFIGURATION.md) say that 0 also disables the exit and restart after a step hang; the engine stays down and refuses admissions until it is stopped |

- With 0 the engine still marks itself down, answers `/health` 503 and refuses admissions. The watchdog's
  `docker stop -t 30`, the driver's teardown or the operator stops it.
- Not changed: the historical `arm.sh` copies that `clear_mode3_hang.sh` runs keep their own `faulted()` pattern;
  the watchdog's `HANG-<label>` file, which they read, now covers an engine-down verdict.
- Tests: `tests/test_harness_hang.py` (19, CPU). Stub runs of `hang_watchdog.sh` against a stub `/health` + `/metrics`:
  503 `step hang` fires once on the first poll (one stacks, one cores, one `docker stop`); any `down` fires;
  `starting` does not. The silence rule still fires once and a healthy engine never does. Also:
  the hang-boot environment (`warm_bracket.sh --dry-run` with each `WATCHDOG` / `CORES` combination, `apply_env`,
  `BOOT_ENV` override), `FATAL_RE` = `FATAL`, and both match `engine down: step hang: ...` and not healthy lines.
- Untested: a real silent hang on the GPU with the new setting (no GPU session).
