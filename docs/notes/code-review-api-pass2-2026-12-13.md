<!-- status: record
conclusion: Second read-only review of the HTTP API, scheduler liveness, startup gate and connection layer on main f64c21e5 (CPU only; cargo test 867 + 6 + 17 + 9 passed). Every first-pass fix (H1/R2, R3, M1-M4, M6, M7, M12, L4) and the liveness and semantics review fixes (F1-F6, F10; F1-F5) do what their status claims, and the two branches compose correctly: one connection layer from the bind on, an atomic handoff, a clean stop never marked down. Three new medium findings, no high: the graceful stop still has no drain deadline and the new connection layer has no write deadline, so a client that stops reading holds the stop until Docker's SIGKILL and the prefix tier is never flushed (F1's guarantee is conditional on ops M8); WW_FAULT_EXIT_SECONDS and five other serve settings are validated only after the multi-minute model load (the M7 restart loop through another door); the fault exit with a still-busy inference thread returns from main and runs process-exit teardown under a thread stuck in the CUDA driver (suspected hang, no restart). Prefix pass-2 N2: the fault-exit half is fixed on main by the bounded worker wait; the idle half is unchanged. No fixes made. Status 2026-12-13: N1-N3 and L1 fixed on branch fix/api-pass2 (section 5).
link: code-review-api-2026-12-13.md
-->
# Code review, pass 2: HTTP API, liveness and server after the 2026-12-13 fixes

Second read-only review of the API layer on the merged `main`, for whoever fixes the API layer next. It verifies
the first-pass fixes and lists the new major findings, each with a failing scenario, a bounded fix and a test.

- **Scope:** `src/api.rs`, `src/api/*` (`liveness.rs`, `startup.rs`, `http_server.rs`, `scheduler.rs`,
  `live.rs`, the test modules), `src/cuda_fault.rs`, `src/chat.rs` (stop hold-back, malformed calls, Responses
  fields), `src/main.rs` (boot order), `tools/ww` status handling, the Compose healthcheck.
- **Base:** `main` at `f64c21e5`. CPU only; nothing was changed in code.
- **Tests:** `tools/ww_build.sh cargo test --release --locked --features recipe-prefill,flashinfer-prefill`:
  867 passed, 130 ignored; 6; 17; 9 (2026-12-13). Every fix test named below ran and passed.
- **Earlier records:** [first pass](code-review-api-2026-12-13.md),
  [liveness review](api-liveness-2026-12-13-review.md), [semantics review](api-semantics-2026-12-13-review.md),
  [ops review](code-review-ops-2026-12-13.md) M7, M8, M12, [prefix pass 2](code-review-prefix-pass2-2026-12-13.md)
  N2.

## 1. Verification of the first-pass fixes

| Fix | Claim | Holds on main | Evidence |
|---|---|---|---|
| H1 / runtime R2 | Worker panic or exit turns `/health` 503 `down`; the process exits after `WW_FAULT_EXIT_SECONDS` | Yes | `health` reads `liveness` (`src/api.rs:1452-1456`); panic handler marks down, closes the queue, answers held work, re-raises (`src/api/scheduler.rs:1235-1248`); fault select and exit (`src/api.rs:1659-1705`) |
| Runtime R3 + liveness F2, F4 | One sticky-error probe after a failed step, admission or resume; non-blocking | Yes | `probe_after_failure` at `src/api/scheduler.rs:1054`, `:1108`, `:1226`; probe = `cudaSetDevice` + `cudaStreamQuery(null)` + two `cudaGetLastError` per device (`src/cuda_fault.rs:68-90`). Cost: a few µs, only after a failure |
| Liveness F1 | A graceful stop never exits non-zero, never logs `engine down`, always joins the worker | Partly | The decision is correct: `down_at_stop` is read before `stopping` is set (`src/api.rs:1667-1668`), the worker marks down only when `stopping` is false (`:1642-1643`), the clean path joins (`:1709`). "Always joins" holds only when the drain ends before Docker's SIGKILL: [N1](#n1-the-graceful-stop-has-no-drain-or-write-deadline) |
| Liveness F3 | Fault exit waits up to 30 s for the worker so the prefix tier flushes | Yes, bounded | `runtime.shutdown_timeout` drops the queue senders, the worker leaves its down loop (`src/api/scheduler.rs:882-888`) and drops the engine; wait at `src/api.rs:1688-1704`. Residual: [N3](#n3-the-fault-exit-with-a-busy-worker-runs-process-exit-teardown) |
| Liveness F5 | DSpark sidecar errors latch only when sticky | Yes | Not re-read in `model.rs`; the latch decision goes through `cuda_fault::probe` as claimed in the review |
| Liveness F6 | `select_cards` before the bind | Yes | `src/main.rs:241` before `Startup::bind` at `:245-248`; `configure_cublas_pool` earlier (`:228`); no other `set_var` after the bind |
| Liveness F10 | A panic in a connection task no longer leaks `connections_open` | Yes | `Open` guard decrements in `Drop` (`src/api/http_server.rs:288-300`), owned by the task (`:422`) |
| Ops M7 | Bind before the load; only 503 before readiness; atomic handoff; `WW_HTTP_*` on the gate | Yes | `Startup::bind` reads `HttpLimits::configured()` and serves the gate through `http_server::serve` (`src/api/startup.rs:100-122`); `gated` swaps under a `RwLock` (`:61-70`); `/health` 503 `starting`, every other path 503 with `retry-after: 5` (`:73-85`). An error after the bind drops the runtime and the listener; `main` exits 1 |
| M1 | `lock_metrics` recovers a poisoned lock; `catch_panic` answers JSON 500 | Yes | `src/api.rs:394-405`, `:1480-1491`; no production `metrics.lock().unwrap()` left |
| M2 + semantics F1, F3, F4 | Stops search only the answer; held stop flushes as a stop; marker start held with a stop; shortest stop at a tie | Yes | `Parser::push` (`src/chat.rs:1095-1210`): `filter(|_| text)`, `hold.min(len - pending)` (`:1142`), tie key `(i, len)`; `length` computed after the final push (`src/api.rs:2164`) |
| M3 + semantics F2 | A calls block that does not parse is answer text; stops apply to it | Yes | `malformed_block` (`src/chat.rs:1066-1083`), `abandon_call` at EOS only (`src/api.rs:2169-2173`) |
| M4 + semantics F5 | Header, idle and cap deadlines; idle connections yield at the cap; cap counted per server | Yes | `Conn::expired` (`src/api/http_server.rs:218-246`); `active` count (`:407`, deadline closure) |
| M6 | `ClientGone` is a cancellation: `requests_cancelled`, row phase `cancelled` | Yes | `cancel_active` / `cancel_job` (`src/api/scheduler.rs:535-560`); `liveness_tests` cancellation tests pass |
| L4 | Constant-time key compare | Yes | `key_compare_matches_only_the_exact_key` passes |
| Ops M12 | Responses carries the common fields | Yes | `chat::tests::responses_carries_the_common_fields` passes |
| Prefix pass-2 N2 | Deferred / in-flight stores lost while idle and on the fault exit | Fault-exit half fixed by F3; idle half open | Hook: `Drop for PrefixCache` (`src/prefix.rs:798-806`: `land(true)`, `flush_deferred`, `persister.finish`), reached only through the worker's engine drop (`src/api.rs:1638-1646`). The idle wait still has no timeout (`src/api/scheduler.rs:994-1004`), so an idle server keeps deferred entries RAM-only |

Usage after the stop and tool-call changes: every decoded token is counted before parsing (`src/api.rs:2133-2146`),
so the raw text of a malformed call and held-back stop text are completion tokens; tokens of the same step after a
fired stop are not counted. Consistent across wires (one `consume`).

Server behaviour checked and sound:

| Area | Result |
|---|---|
| SSE framing | hyper http1 sends an unknown-length body chunked; the dispatcher flushes each loop; `KeepAlive::default()` pings every 15 s (`src/api.rs:855-856`); the `Tracked` wrapper passes `size_hint` and `is_end_stream` through |
| Body limit | `DefaultBodyLimit` 32 MiB through `http_body_util::Limited`, enforced per frame while buffering; auth runs first, so an unauthenticated body is never read; an unread body is drained once, then the connection closes |
| Auth | Every route except `/health`, the 404 fallback and 405 sits behind `authenticate` (`src/api.rs:1493-1518`); the starting gate answers 503 to every path without reading the request |
| Gate under the cap during a load | The Compose healthcheck and `tools/ww` open one short connection per probe (HTTP/1.0 or per-call `urlopen`); kept-alive 503 clients have `served > 0` and yield at the cap. No accumulation |
| New `unwrap`/`expect` on request paths | One: `acquire_owned().expect(..)` on a semaphore that is never closed (`src/api/http_server.rs`). Safe |
| Boot order | env check (`src/main.rs:223`), cuBLAS pool, API config, card check, bind, tokenizer, `Model::open` (`:252`). Everything before the bind fails without binding |

## 2. New findings

| Id | Severity | Finding | File:line | Trigger | Label |
|---|---|---|---|---|---|
| N1 | Medium | The graceful stop has no drain deadline, and the connection layer has no write deadline: a response the client does not read holds its connection slot and the stop until SIGKILL, so the worker is never joined and the prefix tier never flushes | `src/api.rs:1674`; `src/api/http_server.rs:222-226`, `:411-412` | A streaming client that stops reading (suspended process, sleeping laptop, dead NAT path), then `ww down` / harness `stop_production` | verified (code path); suspected (frequency) |
| N2 | Medium | `WW_FAULT_EXIT_SECONDS`, `WW_MAX_SEQS`, `WW_MAX_LIVE_SEQS`, `WW_SWAP_QUANTUM_STEPS`, `WW_PREFIX_WAIT_MS` and the swap budgets are validated only after `Model::open`: a typo costs a full load, then `restart: always` loops it | `src/api.rs:1569-1571`, `:1584-1587`; `src/env_registry.rs:226-243` | A bad value in `deploy/.env` (e.g. `WW_FAULT_EXIT_SECONDS=30s`) | verified |
| N3 | Medium | The fault exit with a still-busy inference thread returns from `main`; process-exit teardown (C `exit`, CUDA runtime handlers) runs while that thread is inside the driver and can hang, so the container never exits and never restarts | `src/api.rs:1697-1705`; `src/main.rs:204-209` | A device hang that outlives `FLUSH_WAIT` | suspected |

No new High: N1 loses prefix checkpoints and delays a stop; N2 delays a boot; N3 needs a hung device.

## 3. Medium findings

### N1. The graceful stop has no drain or write deadline

**Failing scenario.**

1. A direct client (pi, omp `--direct`, a script) streams from the engine, then stops reading: the process is
   suspended, or the laptop sleeps and the path drops without a reset.
2. The engine's slow-reader rule cancels the request after 3 s (`WRITE_TIMEOUT`), but hyper still holds the
   connection: the socket's send buffer is full and its write never completes.
3. `tools/ww down` sends SIGTERM. `serve` waits for the listener without a bound:
   `Some((&mut server).await)` (`src/api.rs:1674`). `http_server::serve` waits for every slot:
   `slots.acquire_many(limits.max_connections)` (`src/api/http_server.rs:412`).
4. The connection never ends: a live peer that does not read keeps a zero window open indefinitely; a vanished
   peer is dropped only by TCP retransmission (~15 min with Linux defaults, estimate).
5. A second SIGTERM or SIGINT is swallowed: Tokio's handlers stay installed after the first one.
6. At `stop_grace_period: 4m` Docker sends SIGKILL. The process exits 137 without `worker.join()`, so
   `Drop for PrefixCache` never runs. In-flight async stores and deferred persists are lost (prefix pass-2 N2's
   loss mode), and every harness stop waits the full 4 minutes.

The same holds for any long stream at stop time (ops M8, still open). The connection layer adds the write side:
while a request is in flight only a stalled request body counts (`src/api/http_server.rs:222-226`), so such a
connection also holds one of the 1,024 slots for as long as the socket stays open.

**Evidence.**

- `Conn::expired` returns early for `in_flight > 0`; the response body carries the `InFlight` guard
  (`src/api/http_server.rs:439`), which hyper drops only after the body was written.
- `TrackedIo::poll_write` records nothing (`src/api/http_server.rs`, `impl AsyncWrite for TrackedIo`).
- The fault path bounds the same wait with `DRAIN` (`src/api.rs:1672`); the SIGTERM path does not.

**Suggested fix (bounded).**

- Write deadline: record `write_pending_since` in `TrackedIo::poll_write` when it returns `Pending` and clear it
  on progress. `expired` closes an in-flight connection whose write has been pending longer than
  `WW_HTTP_IDLE_TIMEOUT_S` (or a new `WW_HTTP_WRITE_TIMEOUT_S`, default 60 s). Counter
  `http.closed_write_stalled`.
- Drain deadline (ops M8): on SIGTERM, bound `&mut server` with a `WW_SHUTDOWN_DRAIN_S` below the grace period
  (default 200 s). Then call `gate.release()`, so the queue closes once the remaining slots end, and join the
  worker (the prefix flush). Exit at once on a second signal.

**Tests to add.**

- `http_server::tests`: a socket client with a small `SO_RCVBUF` requests a route that streams 4 MiB and never
  reads. With a 200 ms write deadline the server closes the connection, `closed_write_stalled` is 1 and
  `connections_open` returns to 0.
- The same client, then the shutdown future: `serve` returns within the drain bound.

### N2. Serve-time settings are validated after the model load

**Failing scenario.** An operator sets `WW_FAULT_EXIT_SECONDS=30s` (or `-1`, or `WW_MAX_LIVE_SEQS=32x`) in
`deploy/.env` and runs `ww up`.

1. `env_registry::check_boot` passes (`src/main.rs:223`): the names are registered, but none is in `env::INTS`,
   `BOOL01`, `CHOICES` or the runtime-flag table, so `refusal` returns `None` (`src/env_registry.rs:226-243`).
2. The bind succeeds; `Model::open` loads for minutes and pins about 70 GB of host RAM (`src/main.rs:252`).
3. `serve` fails at `Limits::configured()?` or `parse_fault_exit(..)?` (`src/api.rs:1569-1571`), after warm-up at
   `SwapStore::configured()?` and `PrefixWait::configured()?` (`:1584-1587`).
4. `main` exits 1 and `restart: always` repeats the full load. This is the loop ops M7 removed for a taken port.

`WW_FAULT_EXIT_SECONDS` is new today. The other names predate the review, but the ops-review rule "a bad value
fails the boot" (CONTRIBUTING.md, "Reading the environment") is meant to catch them before the load. The registry
test checks only one direction: every `env::INTS` entry is a `kind = "int"` flag, not every `kind = "int"` flag an
`env::INTS` entry (`src/env_registry/tests.rs:498-520`). The `WW_HTTP_*` limits are int-kind and outside `INTS`
too, but `Startup::bind` parses them before the load.

**Suggested fix.** Validate these values in the boot check:

- register them in `env::INTS` with their ranges, for example `WW_FAULT_EXIT_SECONDS` 0–86400 and
  `WW_PREFIX_WAIT_MS` 0–10000, and keep the readers' own parse as the source of the message;
- or call `Limits::configured`, `parse_fault_exit`, `PrefixWait::configured` and `SwapStore`'s budget parse from
  `engine_main` before the bind, as `ApiConfig::from_env` already is.

**Test to add.**

- A registry test: every `kind = "int"` flag in `tools/configuration.toml` is in `env::INTS` or on an explicit
  list of names validated before the load, with the reason.
- `verdict` refuses `WW_FAULT_EXIT_SECONDS=30s` and `WW_MAX_LIVE_SEQS=0`.

### N3. The fault exit with a busy worker runs process-exit teardown

**Failing scenario.**

1. The device hangs: a kernel or copy never completes, so the inference thread or the prefix store thread blocks
   inside a CUDA call. A sticky error raised elsewhere, or a panic, marks the engine down.
2. After the grace, `DRAIN` and the runtime shutdown, `serve` waits `FLUSH_WAIT` (30 s). The worker is still busy,
   so `serve` logs `still busy after 30 s` and returns the error (`src/api.rs:1697-1705`).
3. `main` returns `ExitCode::FAILURE` (`src/main.rs:204-209`). The C runtime's `exit` then runs `atexit`
   handlers and static destructors, including the CUDA runtime's own, while the stuck thread is inside the driver.
4. If that teardown blocks on a driver lock the stuck thread holds, the process never exits. The listener is
   already closed, so the healthcheck fails, but `restart: always` acts only on exit. The engine stays down until
   a manual restart: H1's failure mode on its last path.

**Evidence.**

- Verified: the busy branch returns normally; nothing in `src/` calls `_exit` (`grep` for `process::exit` and
  `_exit` finds only the unrelated `abort` sites in `src/runtime.rs:2455-2459`).
- Suspected: CUDA's process-exit behaviour with a thread blocked in the driver. The CUDA runtime is closed source
  and was not exercised. Liveness review gate 5 (an injected sticky fault) does not cover a hang.

**Suggested fix.** In the busy branch only, after the log line, end the process without exit handlers:
`std::io::stderr().flush()`, then `libc::_exit(1)`. Pending persists are lost there anyway (the log says so). The
branch where the worker finished keeps the normal return.

**Test to add.**

- A unit test of the decision (worker finished: return the error; busy: the `_exit` path), with the exit call
  behind a function pointer the test replaces.
- A GPU gate for the hang: a test-only kernel that spins on a flag the host never sets (behind a cargo feature,
  as `pdl-check`), plus a sticky fault on the other device. Expect `still busy`, then process exit within
  `FLUSH_WAIT` + 1 s and a Docker restart.

## 4. Noted (Low)

| Id | Note |
|---|---|
| L1 | `compose.yml` does not pass `WW_FAULT_EXIT_SECONDS` through (no `env_file`; it is absent from `environment:`), so `0` (report only, keep the process for inspection) set in `deploy/.env` never reaches the engine |
| L2 | An idle own-output step that fails is only logged (`src/api/scheduler.rs:992`): no sticky probe, so the next request's admission fails first, then probes |
| L3 | The `down` 503 has no `retry-after` (the `starting` 503 has `5`). Requests refused while down are counted as `request_errors` `internal` (`refuse_all` records each) |
| L4 | After a fault `DRAIN` timeout, `gate.release()` runs while connections are still open; a request on one of them in the next 5 s gets 503 `starting (loading)` instead of `down` |
| L5 | F1 has no serve-level test: `stopping` and `down_at_stop` are only exercised through `exit_result` |
| L6 | EOS is counted when a held stop fires on the final push of an EOS step: `stopped` is read before that push (`src/api.rs:2153-2154`); one extra completion token |
| L7 | No `TCP_NODELAY` on accepted sockets (axum set none either): Nagle plus delayed ACK can batch small SSE events on a non-loopback path |
| L8 | Up to `WW_HTTP_MAX_CONNECTIONS` x 32 MiB request bodies can be buffered at once (32 GiB at the defaults; authenticated, or anyone on an open server). The cap bounds what was unbounded before M4 |

## 5. Status 2026-12-13: N1, N2, N3 and L1 fixed (branch `fix/api-pass2`)

Appended record; the findings above are unchanged. Not merged when written. L2–L8 are out of scope.

| Id | Status | Change |
|---|---|---|
| N1 | fixed | Write deadline `WW_HTTP_WRITE_TIMEOUT_S` (default 60 s, 0 = off): a response write pending that long closes the connection, in flight or not (`/metrics` `http.closed_write_stalled`). Drain deadline `WW_SHUTDOWN_DRAIN_S` (default 120 s, 0 = none): then the remaining connections close (`http.closed_at_shutdown`), the router is released and the worker joined; exit code 0. A second SIGTERM or SIGINT shortens the rest to 5 s |
| N2 | fixed | The boot check runs the readers' own parses before the model loads (`env_registry::PARSED`, `src/api/boot_env.rs`). It covers the six serve-time names and the swap budgets, plus the load-time integers with a pure parser. Three more load-time names joined `env::INTS`. A registry test fails for any `kind = "int"` setting without a boot-time check |
| N3 | fixed | Fault exit with the inference thread still busy after `FLUSH_WAIT`: log, flush stdout and stderr, then `_exit(1)` (no exit handlers, no CUDA teardown). The finished branch returns normally. API.md "Health" |
| L1 | fixed | `compose.yml` passes `WW_FAULT_EXIT_SECONDS` (default 30), and the two new names |

Design notes:

- The two slow-reader limits are independent and both stay:
  - the per-event 3 s limit (`WRITE_TIMEOUT`) cancels the generation;
  - the write deadline frees the connection, which the cancellation cannot do while the socket's send buffer is
    full.
- The write clock restarts at every accepted byte, so a stream that keeps reading is never cut.
- Defaults sum below the Compose `stop_grace_period` (4 min): 120 s drain, 5 s close wait, then the worker's prefix
  flush.
- N2 boot checks cover these load-time names:
  - with a pure reader parse (`PARSED`): decode arena, hop fusion, meminfo cache, peer output ring, prompt buffer
    release, scratch recovery margin, `WW_SPEC_K` / `WW_SPEC_K_SOLO`, `WW_TP2_PRELOAD_LAYERS`,
    `WW_TRANSIENT_POOL_MIB`;
  - in `env::INTS`: `WW_PREFILL_SHARD_MIN_REMAINING` (now read through `env::int_or`), and `WW_PREFIX_RAM_MIB` /
    `WW_PREFIX_DISK_MIB` (`src/prefix.rs` keeps its own read; the file belongs to the prefix pass-2 fix).
- Two of these readers used to log and switch their feature off on a bad value (`WW_MEMINFO_CACHE_*`,
  `WW_PROMPT_BUFFER_RELEASE_*`); such a value now fails the boot (CONTRIBUTING.md, "Reading the environment").
- Empty values: `WW_SPEC_K`, `WW_MAX_SEQS`, `WW_MAX_LIVE_SEQS`, `WW_SWAP_QUANTUM_STEPS`, `WW_PREFIX_WAIT_MS` and the
  swap budgets now read an empty value as the default (the convention), where they failed before.
- Exempt integers (`INT_NO_BOOT_CHECK`, each with its reason): `WW_DEFAULT_MAX_TOKENS` (parsed before the bind), the
  `WW_HOP_STAGE0_*` test variables, `WW_NVCC_*` (build only), `WW_TEST_CUDA_DEVICE`. The test also checks that
  `serve`, the scheduler, `liveness`, `shutdown` and `swap` read none of them.

Tests (all over real sockets where a socket is involved):

| Finding | Test |
|---|---|
| N1 | `api::http_server::tests::a_stalled_write_expires_in_flight_too`, `a_client_that_stops_reading_is_closed_by_the_write_deadline` (4 KiB receive buffer, 200 ms deadline), `the_close_trigger_ends_a_stop_that_a_stalled_client_holds` |
| N1 | `api::shutdown::tests::a_client_that_stops_reading_cannot_hold_the_stop_and_the_worker_is_joined`: stop sequence without a model; drain 400 ms, then close, queue release, worker join |
| N1 | `the_drain_ends_early_when_idle_and_a_second_signal_shortens_it`, `drain_parses_default_zero_and_rejects_garbage` |
| N2 | `env_registry::tests::serve_settings_fail_before_the_load` (the note's scenarios, among them `WW_FAULT_EXIT_SECONDS=30s`, `WW_MAX_LIVE_SEQS=0` and `32x`), `every_integer_setting_is_checked_before_the_load` |
| N3 | `api::shutdown::tests::a_busy_worker_after_the_fault_wait_chooses_the_hard_exit` (the decision, without exiting) |

- Failing first: with the write-stall check or the `PARSED` refusals disabled, `a_stalled_write_expires_in_flight_too`,
  `a_client_that_stops_reading_is_closed_by_the_write_deadline` and `serve_settings_fail_before_the_load` fail.
- `cargo test --release --locked --features recipe-prefill,flashinfer-prefill`: 876 passed, 130 ignored; 6; 17; 9
  (2026-12-13; 9 new tests).
- Python suite: 429 tests, OK (5 skipped).
- Not run: the GPU gate for N3 (a spinning test kernel plus a sticky fault); `_exit` is exercised only by its decision.

