<!-- status: record
conclusion: MERGE-with-fixes. Review of fix/api-liveness (b1494aaf: API review H1, M1, M6, L4; ops M7; runtime R3). Six defects fixed on review/api-liveness-fixes: a normal SIGTERM stop could race into a fault exit that skipped the prefix tier's flush (F1); a sticky error surfacing at admission or resume was never probed (F2); the fault exit never waited for the inference thread, so pending persists were lost (F3); the probe read only the thread's last error (F4); a stale DSpark sidecar latched gpu_fault and, with the new exit, would restart production on every matching request (F5); CUDA_VISIBLE_DEVICES was set after Tokio's threads started (F6). The branch also carries the composition with review/api-semantics-fixes (bind-first gate served by the custom HTTP server). Cargo 854 + 6 + 14, Python 429 OK. GPU gates listed, not run (CPU-only review).
link: code-review-api-2026-12-13.md
-->
# Review: engine liveness and startup (`fix/api-liveness`), 2026-12-13

Independent CPU-only review of the fixes for [API review](code-review-api-2026-12-13.md) H1, M1, M6 and L4,
[ops review](code-review-ops-2026-12-13.md) M7 and [runtime review](code-review-runtime-2026-12-13.md) R3, for
whoever merges the branch or runs its GPU gate.

## 1. Verdict and branches

**MERGE-with-fixes:** merge `review/api-liveness-fixes`, not the feature branch alone.

| Branch / commit | Content |
|---|---|
| `fix/api-liveness` `b1494aaf` | The reviewed branch (fix `03c956c2`, follow-up `090ab82e`, merge of main `858f94e8`) |
| `review/api-liveness-fixes` `658b636b` | The six fixes below, on top of the feature branch |
| `review/api-liveness-fixes` `b5c7292c` | Merge of `origin/review/api-semantics-fixes` (`7dd53ed8`): the composition of section 5 |
| `review/api-liveness-fixes` (head) | This note, the Compose start period, docs |

Merging the head also merges `review/api-semantics-fixes`; its own review is
[api-semantics-2026-12-13-review.md](api-semantics-2026-12-13-review.md). To take the liveness fixes alone, merge
`658b636b`; the second merge then needs the resolution in section 5.

## 2. Findings, ranked

| Id | Severity | Finding | Status |
|---|---|---|---|
| F1 | High | A normal SIGTERM stop can turn into a fault exit that skips the prefix tier's flush | Fixed |
| F2 | Medium | A sticky error that surfaces at admission or resume is never probed | Fixed |
| F3 | Medium | The fault exit never waits for the inference thread: pending prefix persists are lost | Fixed |
| F5 | Medium | A DSpark sidecar that fails validation latches `gpu_fault`; with the fault exit, production restarts on every request for that prefix | Fixed |
| F4 | Low (unverified on a GPU) | The probe reads only the scheduler thread's last error | Fixed |
| F6 | Low | `select_cards` sets `CUDA_VISIBLE_DEVICES` after the bind started Tokio's worker threads | Fixed |
| F7 | Low | Session `idle_check.py` scripts count `cancelled` rows as live | Documented |
| F8 | Low | The harness `load_key` probe reads a starting server as open | Recorded |
| F9 | Low | `cudaErrorUnknown` (999) latches even when the first `cudaGetLastError` cleared it | Recorded |
| F10 | Low | A panic in a streaming body closes the connection without an error event; with the custom server it also leaks one `connections_open` | Documented / recorded |
| F11 | Info | The Compose start period (300 s + 3 x 15 s) is shorter than a slow cold boot | Raised to 600 s |

### F1: a clean stop races into a fault exit (`src/api.rs` `serve`)

**Mechanism:**

- The worker closure called `mark_down("inference thread exited (job queue closed)")` after every return from
  `schedule` (follow-up `090ab82e`).
- On SIGTERM `serve` drains the listener, then `gate.release()` drops the router, which closes the job queue.
- The idle worker wakes, leaves its loop and marks the engine down within microseconds.
- Right after `block_on` returns, `serve` evaluated `exit_result(&liveness, ...)`. If the worker had already marked
  the engine down, the result was an error.

**Failing scenario:** `tools/ww down` (or a harness `stop_production`) on an idle engine.

- The process can exit 1 instead of 0.
- The non-zero path returns without `worker.join()`, so `PrefixCache::drop` never runs. That drop lands async
  stores, writes refused persists from RAM and joins the persist pool. The prefix review's R1 ("flushed at exit")
  silently stops applying ([prefix review R1](prefix-async-2026-12-13-review.md)).
- Even when the race goes the other way, every clean stop logged `engine down: inference thread exited ...`.

**Fix:**

- A `stopping` flag is set before the listener stops; the worker marks the engine down only if the queue closed
  while serving.
- `exit_result` takes the down reason read when the listener began to stop, not later.
- Test: `liveness::tests::fault_shutdown_fires_after_the_grace_and_only_when_enabled` (a reason marked after the
  stop is not a fault exit).

### F2: sticky errors at admission or resume (`src/api/scheduler.rs`)

**Mechanism:** the probe ran only after a failed step. `admit` (`engine.start`: prefix restore copies, the first
GPU work of a request) and `resume` failures answered the request and continued.

**Failing scenario:** a sticky error with no session resident. Every new request fails at admission with a 500,
no step ever runs, and `/health` stays 200: the H1 failure mode on the admission path.

**Fix:**

- `probe_after_failure` runs after a failed step, admission or resume.
- After a probe marks the engine down, the pass admits nothing more and skips the step; the loop top answers
  everyone.
- Tests: `a_sticky_error_at_admission_marks_the_engine_down`, and the other side,
  `a_non_sticky_admission_error_fails_only_its_request`.

### F3: the fault exit dropped pending persists (`src/api.rs` `serve`)

**Mechanism:** on a fault exit `serve` shut the runtime down and returned at once. The inference thread owns the
model and its prefix tier, and the tier writes its pending persists in its drop.

**Answer to the review question:** the persist work is host-only disk I/O and safe after a GPU fault. `land(true)`
in the same drop waits for GPU copies; on a sticky context it returns an error at once, on a hung device it could
block.

**Fix:**

- After the runtime shutdown (which drops the handler tasks and with them the job queue's senders), `serve` waits
  up to `FLUSH_WAIT` (30 s) for the thread to end, then exits non-zero either way.
- The log says which happened: `inference thread ended (prefix tier flushed)` or `still busy after 30 s`.
- Lost persists leave only `.tmp` files, which the next boot removes (`prefix_tier.tmp_files_removed`).

### F5: a stale sidecar latched the engine fault (`src/model.rs`)

**Mechanism:**

- Every DSpark snapshot or restore error set `gpu_fault` (four sites): the own-output window, the cached sidecar
  at admission, the turn-clip restore, and both store paths.
- `DraftAttention::restore` first runs `validate_snapshot`, a host-only check ("incompatible DSpark snapshot
  position or layout"). A failed `to_device` allocation is not sticky either.
- On main a latch left the engine failing every request until someone restarted it. With this branch it marks the
  engine down and exits after 30 s.

**Failing scenario:** a disk-tier sidecar that fails validation (a layout change without an epoch bump, a
truncated write the checksum did not cover). Each request with that prefix latches the fault. Production restarts
(one full boot), and the next request for the same conversation does it again.

**Fix:**

- `Model::draft_fault` latches only when `cuda_fault::probe` finds a sticky error. Otherwise only the request fails
  and the error says so.
- The scheduler's `BatchEngine::fault` path is unchanged.

### F4: the probe saw only this thread's errors (`src/cuda_fault.rs`)

**Mechanism:** `cudaGetLastError` returns the calling thread's last error. A sticky error first raised on another
host thread (the prefix-store and persist threads, the MoE pools) is reported by the next runtime call that checks
the context. `cudaSetDevice` on an initialised device need not be such a call.

**Fix:**

- The probe now makes one `cudaStreamQuery` on the legacy default stream per device.
- The query enqueues nothing and never waits, so it cannot stall the scheduler or deadlock with in-flight streams.
- Its own result latches when it is a sticky code; `cudaErrorNotReady` (600) never does.
- Test: `cuda_fault::tests::a_sticky_stream_query_latches_not_ready_does_not`.
- Not verified on a GPU (no injection hook exists, section 7).

**Classification check:** the codes and names of `STICKY` match `cudaError_t` (214, 700, 702, 710, 714–719, 999).
Codes outside the list are still caught by the "the first call did not reset it" rule. Non-sticky errors are reset
by the first call and never latch. These include `cudaErrorMemoryAllocation` (2), `cudaErrorInvalidValue` (1),
`cudaErrorLaunchOutOfResources` (701) and an OOM the scratch recovery could not absorb.

### F6: environment write after the bind (`src/main.rs`)

`select_cards` calls `std::env::set_var("CUDA_VISIBLE_DEVICES", ...)` when the variable is unset; the comment at
`configure_cublas_pool` states the invariant ("while the process is still single-threaded").

- `Startup::bind` now ran before it and starts Tokio's worker threads.
- Rust's own `env::var` takes the environment lock, but C code (glibc, CUDA) reading the environment does not.
- Fix: `select_cards` runs before the bind. A taken port now fails after the card check (about a second), not
  after the load.

### F7: `cancelled` rows in session scripts

- `benchmarks/results/agents/session-*/idle_check.py` (sessions S, T, U, W, AC) treat every row whose phase is not
  `"done"` as live.
- A finished `cancelled` row stays in the last-16 list, so a copied script waits up to 60 x 30 s for a cancelled
  request to scroll out.
- The tracked tools (`ww-top`, the harness, `benchmarks/harness/analysis/`) do not test `phase == "done"`.
- The dated scripts are records and stay as they are. API.md now says to test `finished_at`, and the next session
  script must do so.

### F8: the harness key probe while starting

- `lib.sh` `load_key` treats a server as open when no key is configured locally and an unauthenticated
  `GET /v1/models` is not a 401.
- A starting engine answers 503 to every route before any key check. With no local key at all, the clients then get
  401s once the engine serves.
- Only a host without any key file is affected. API.md "Health" now states the behaviour.

### F9, F10, F11

- **F9:** 999 in `STICKY` is conservative: an unknown error that the first call clears still takes the engine down.
  Real sticky errors never clear, so the reset rule alone would suffice. Kept; revisit if a 999 shows up in a
  `request_errors` line without an Xid.
- **F10:** `catch_panic` covers the handler until it returns a response. A panic while hyper polls a stream body
  ends that connection's task: the client sees a truncated stream, no error event (now in API.md).
  - With the custom server, `connection()` then skips its `OPEN.fetch_sub`, so `/metrics` `http.connections_open`
    stays one too high. The slot permit is released by unwinding.
  - A drop guard for `OPEN` is the fix; it belongs to the semantics branch's owner.
- **F11:** the Compose healthcheck counted failures after 300 s. A production roll took ~1.5 min
  ([session AC](../../benchmarks/reports/session-ac-20261213.md)); a boot with a cold page cache is slower (not
  measured). A boot past the 345 s budget makes `ww up --wait` fail on `unhealthy` while the engine is still
  loading. The start period is now 600 s; a passing check ends it at once.
  - Unchanged by this branch: a connection refused and a 503 `starting` both fail the check's `' 200 '` test.
  - `server_up` in `lib.sh` waits for the `^serving` log line (2,000 s); the new `listening on` line does not match it.

## 3. Checked and sound

| Area | Result |
|---|---|
| Down semantics | `EngineDown` answers 503 at intake and for held JSON requests; streams get the wire's error event (`refuse_all`); a worker panic answers held work with 500 / error event, then re-raises |
| Non-sticky failures | Per-request only: the probe's first `cudaGetLastError` resets them; the new test pins it at admission |
| Probe cost | Two or three non-blocking calls per device, only after a failure; restores the current device |
| Devices 0/1 | Container-local indices of the two engine GPUs (`NVIDIA_VISIBLE_DEVICES=${WW_GPUS}`); `count.min(2)` never touches a third device |
| Xid gate | The probe does not touch the kernel log; the harness's Xid count still sees the fault. The engine's `engine down: sticky CUDA error ...` line names the device and code next to it |
| `WW_FAULT_EXIT_SECONDS=0` | The worker stays in its down loop and still services `/admin/flags` (`flags.service`); `/health` 503 `down`; `ww status` prints `down: <reason>` and exits 1. After a worker panic `/admin/flags` changes are refused (the store is closed), reads still answer |
| Restart loop | `restart: always` with no back-off of its own; Docker's back-off resets after 10 s of running, so a fault that survives a restart costs one boot (a roll took ~1.5 min in session AC) + 30 s per cycle and stays visible in `ww status`. Acceptable for a broken card; now stated in API.md |
| Startup gate | `gated` reads the router per request under a read lock; a request that began before `ready` gets 503, every later one (also on a kept-alive connection) the engine's router with its auth. Nothing but 503s is served before `ready` |
| Signals | No handler before `serve`; `compose.yml` has `init: true`, so SIGTERM during the load kills the engine at once and the kernel releases the port, as before the branch (the runtime created by the bind installs no handler) |
| `lock_metrics` | `Metrics` under the lock is statistics plus the row table: a torn update can miscount a counter or leave one row unfinished; `prefix_wait.max_ms` and `Preparing` (an atomic) do not depend on it |
| Cancellation | Five points: closed before admission (`admit`, intake `try_recv`, `waiting` retain), between steps (`refresh`), during a step (`ClientGone` through anyhow's context chain); never in `request_errors`; `requests_cancelled` separate from `requests_completed` |
| L4 | Both headers are compared over the longer length each; a missing header is not secret |
| Conventions | `WW_FAULT_EXIT_SECONDS` in `env_registry` and `tools/configuration.toml` (boot-only, reason given), `CONFIGURATION.md` regenerated, no pre-rename literals, `tower` moved to dependencies, no keys in the diff |

## 4. Tests

| Suite | Result (2026-12-13) |
|---|---|
| Engine `cargo test --release --locked --features recipe-prefill,flashinfer-prefill` (`tools/ww_build.sh`) | Feature branch 825 + 6 + 14; fixes `658b636b` 828 + 6 + 14; composition `b5c7292c` 854 passed, 130 ignored; 6; 14 |
| `cargo test --locked -p ww-top` | 22, 1, 56, 11 passed |
| Python `unittest discover -s tests` | 429 OK, 5 skipped (composition) |
| Docs | `check_links`, `check_names`, `gen_configuration --check`, `gen_notes_index --check` clean |

New tests: `a_sticky_error_at_admission_marks_the_engine_down`, `a_non_sticky_admission_error_fails_only_its_request`,
`cuda_fault::tests::a_sticky_stream_query_latches_not_ready_does_not`, and the F1 case in
`liveness::tests::fault_shutdown_fires_after_the_grace_and_only_when_enabled`.

## 5. Composition with `fix/api-request-semantics`

Done on this branch (`b5c7292c`, merging `review/api-semantics-fixes` `7dd53ed8`); conflicts in `src/api.rs`,
`CONFIGURATION.md` and the two review notes.

| Piece | Resolution |
|---|---|
| Listener | `Startup::bind` reads `HttpLimits::configured()` (a bad `WW_HTTP_*` value fails before the load), logs `describe()`, and serves the gate router with `http_server::serve(listener, gate, limits, stop.notified())` instead of `axum::serve` |
| Handoff | Unchanged: the gate's fallback hands each request to the engine router (`oneshot`); the custom server's per-connection service clones the gate router, so header and idle deadlines and the cap apply from the bind on, also to the starting answers |
| `serve` | Keeps the liveness version (gate `ready`, fault select, `DRAIN` timeout on the server task, bounded worker wait); the semantics version's second `TcpListener::bind` and its `http_server::serve` call are dropped. `open_server_warning` and the new `Metrics` fields (`tool_call_parse_failures`, `http`) are kept |
| Fault drain | `http_server::serve` waits for every connection after the stop; the fault path's `timeout(DRAIN)` still bounds it, and `refuse_all` has already ended every stream with an error event |
| Notes, `CONFIGURATION.md` | Both status sections kept in order; `CONFIGURATION.md` regenerated |
| Docs | API.md "Limits": the connection layer runs from the bind on |

To redo it on another base, take both module lines, the three `Metrics` sample lines, the liveness `serve`
signature with `open_server_warning` above it, and move the `HttpLimits` read from `serve` into `Startup::bind`.

## 6. Client-visible changes (for the promotion's CHANGELOG entry)

- `GET /health`: 503 `{"status":"starting","phase":"loading"|"warming"}` while the engine loads (the port is bound
  first; other routes 503 with `retry-after: 5`), and 503 `{"status":"down","reason":...}` after a worker panic or
  a sticky CUDA error; then the process exits after `WW_FAULT_EXIT_SECONDS` (30) and restarts.
- New requests on a down engine: 503 `engine is down: <reason>`.
- `/metrics`: `requests_cancelled`; row phase `cancelled`; `health.reason`.
- A panicking handler answers a JSON 500.
- A taken port fails the boot at once.

## 7. GPU gates (one production boot of the fixes branch image)

Not run by this review (CPU only).

1. **Starting to healthy:** `tools/ww down`, then `tools/ww up --no-wait` and `tools/ww status` every 15 s. Expect
   `503 (starting: loading)`, then `(starting: warming)`, then `200`. `ww logs` shows the `http:` limits line and
   `listening on` before `Opened checkpoint`. `ww down` must log no `engine down` line, exit 0, and the next boot's
   `prefix_tier.tmp_files_removed` must be 0 (F1, F3).
2. **Taken port:** with production down, hold the port (`python3 -m http.server $WW_PORT`) and `tools/ww up`. The
   container must exit within seconds with `cannot bind`.
3. **G-0 identity:** prime, coding prime, C1, `plan1`, planning `c72046787758`. The branch does not touch the prompt
   or decode arithmetic, so every hash must hold.
4. **Non-sticky GPU failure stays up:** `model::tests::cuda_hop_late_timeout_fails_its_own_step` injects a hop stall
   (`ds_hop_test_stall_wait`). Add `assert!(crate::cuda_fault::probe().is_none())` after it: a timeout is not sticky.
5. **Injected sticky fault:** no safe hook exists. Proposal: a kernel behind a test-only cargo feature (as
   `pdl-check`) that writes through a null pointer on device 1. Expect `/health` 503 `down` naming
   `cudaErrorIllegalAddress`, a new Xid in the kernel log, `inference thread ended` or `still busy` in the log, an
   exit after 30 s, and a restart. Never in a production image.
6. **Harness restore on a non-zero exit:** `docker kill --signal KILL white-whale` (exit 137, as a fault exit would
   be non-zero). `restart: always` restarts it; `ww status` goes unreachable, then starting, then 200. A harness run
   with `STOP_PRODUCTION=1` that ends while production is restarting must print `production: up` (`ww up --wait`
   accepts a container that becomes healthy within 900 s).

## 8. GPU gates run (appended 2026-12-13, [session AD](../../benchmarks/reports/session-ad-20261213.md))

| Gate (§7) | Result |
|---|---|
| 1 starting to healthy | pass: `503 (starting: loading)` from 5.6 s, `(starting: warming)` at 72 s, `200` at 77 s; `http:` and `listening on` lines before `Opened checkpoint`. `ww down`: exit 0 in 10 s, no `engine down` line (the flush line is printed only on the fault exit, by design). The next-boot `tmp_files_removed` check was not run (scratch tier deleted) |
| 2 taken port | not run |
| 3 G-0 identity | pass (prime, coding prime, C1, `plan1`, planning `c72046787758`) |
| 4 non-sticky failure | `cuda_hop_late_timeout_fails_its_own_step` pass (the probe assertion was not added) |
| 5 injected sticky fault | not run (no hook) |
| 6 harness restore on a non-zero exit | pass with the bench engine: `docker kill --signal KILL white-whale-bench` ended the hold, the harness restored production in 81 s, last line `production: up` |
| Also | `requests_cancelled` 1 and row phase `cancelled` for a client that stopped reading |
