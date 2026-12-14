<!-- status: record
conclusion: Read-only review of the HTTP API, request lifecycle and scheduler at main adeeecf6 (CPU only, no build). One High: an inference-thread panic or a sticky GPU fault leaves the process up with /health 200, so restart: always never fires and every generation request fails until a manual restart. Six Medium: metrics-mutex poisoning cascade, stop sequences matching inside reasoning and tool calls, model DSML slips returned as HTTP 500, no header/idle timeout or connection cap (pre-auth slow-loris), open-server and unbounded-output public defaults, cancellations counted as internal errors or as completions. No client-input panic found in the 39 production unwrap/expect sites of the API layer; no lock-order deadlock found; per-request state is bounded.
-->
# Code review: HTTP API, request lifecycle and scheduler (2026-12-13)

Read-only review for whoever fixes the API layer: a ranked list of major issues, each with a failing scenario,
evidence, a bounded fix and the test to add. Fixes are dispatched separately; nothing here is changed in code.

- **Scope:** `src/api.rs`, `src/api/*` (scheduler, live metrics, request errors, tests), `src/chat.rs`,
  `src/own_output.rs`, `src/prompt_order.rs`, `src/runtime_flags.rs` (`/admin/flags`), `src/main.rs` (`serve`), and
  the wire behaviour documented in [API.md](../../API.md).
- **Base:** `main` at `adeeecf6`. CPU only: a GPU session held the host, so nothing was compiled or run. Every claim
  is "verified by reading" unless marked "suspected".
- **Dependency facts** were read from the locked crate sources (axum 0.8.9, hyper 1.13.0).

## Summary

| Id | Severity | Finding | Where | Reachable from |
|---|---|---|---|---|
| H1 | High | Worker death or a sticky GPU fault is invisible: `/health` stays 200, the process keeps running, every generation request fails | `src/api.rs:1381`, `src/api.rs:1476-1502`, `src/api/live.rs:487-491`, `src/model.rs:2061-2065` | internal (any engine panic or CUDA fault during a request) |
| M1 | Medium | A panic under the metrics mutex poisons it; every later request then panics in its handler (connection reset, no JSON, no log line) | `src/api.rs:726`, `src/api.rs:796`, `src/api/scheduler.rs:594-662` | internal |
| M2 | Medium | Stop sequences match inside the reasoning and inside DSML tool calls (undocumented) | `src/chat.rs:1040-1083` | client |
| M3 | Medium | A malformed DSML tool call from the model fails the whole request with HTTP 500 / `api_error`, discarding the output | `src/chat.rs:968-1012`, `src/api.rs:1951-1954` | client (model output at T > 0) |
| M4 | Medium | No header-read timeout, idle timeout or connection cap: pre-auth slow-loris holds sockets and buffers | `src/api.rs:1362-1387`, `src/api.rs:1490` | client (pre-auth) |
| M5 | Medium | Public defaults: open server on `0.0.0.0` (host networking) and OpenAI-wire output up to the whole window | `src/main.rs:102`, `compose.yml:13`, `deploy/.env.example:9`, `src/api.rs:497-501` | operator |
| M6 | Medium | Cancellations are logged and counted as `internal` errors on one path, silent and shown as `done` on the others | `src/api.rs:595`, `src/api/scheduler.rs:818-822`, `src/api/scheduler.rs:1084-1087`, `src/api/live.rs:338-340` | client |
| L1 | Low | Client-controlled values are echoed unbounded into error bodies and the server log | `src/api.rs:231`, `src/chat.rs:387`, `src/chat.rs:448`, `src/chat.rs:466`, `src/api/request_errors.rs:112-118` | client |
| L2 | Low | Internal engine error text (CUDA, `gpu_fault`) is returned to clients | `src/api.rs:825`, `src/api.rs:1973`, `src/api.rs:1988` | internal |
| L3 | Low | `/admin/flags` is on by default whenever a key is set, behind the same key as inference | `src/runtime_flags.rs:414-439` | operator |
| L4 | Low | API key compared with a short-circuiting `==` | `src/api.rs:866-874` | client |
| L5 | Low | 429s carry no `Retry-After`; `count_tokens` shares the tokenizer semaphore with generation | `src/api.rs:727-730`, `src/api.rs:1465` | client |
| L6 | Low | Divergent per-wire code: `prefix_donor` uses the Anthropic default budget for every wire; Anthropic usage is built twice | `src/api/scheduler.rs:310`, `src/api.rs:1562-1586`, `src/api.rs:1806-1807` | internal |

What was checked and found sound is listed in [Negative results](#negative-results).

## H1. Worker death is invisible to `/health` and to the restart policy

**Failing scenario.** Any panic inside an engine call on the inference thread (`engine.step`, `start`, `suspend`,
`resume`), or a cache snapshot/restore failure that sets `Model::gpu_fault`. After it:

- the inference thread is gone (panic) or every admission fails (`gpu_fault`);
- `POST /v1/messages` and the other generation routes answer 500 (`inference worker is unavailable`, or the
  `CUDA runtime is unavailable ...` admission error);
- `GET /health` still answers 200, `/metrics` `health` still reads `{status: 200, ok: true}`;
- the process does not exit, so `restart: always` (`compose.yml:6`) never restarts it. Docker marks nothing
  unhealthy, because the healthcheck (`compose.yml:162-163`) reads `/health`.

The engine stays down until someone restarts it by hand. The scheduler code expects worker panics: `CloseOnExit`
(`src/api/scheduler.rs:785-794`) answers queued flag requests on exactly that path.

**Evidence.**

- `/health` is a constant: `.route("/health", get(|| async { StatusCode::OK }))` (`src/api.rs:1381`).
- The `/metrics` `health` field is only ever its default `Self { status: 200, ok: true }` (`src/api/live.rs:487-491`);
  nothing assigns it (`rg '\.health\b'` finds no writer).
- `serve` joins the worker only after the HTTP server returned, i.e. after SIGTERM:
  `let served = runtime.block_on(async move { ... axum::serve(listener, app).with_graceful_shutdown(...) ... }); let joined = worker.join()` (`src/api.rs:1479-1502`).
- With the receiver dropped, intake answers 500: `Err(_) => wire.logged_error(StatusCode::INTERNAL_SERVER_ERROR, ErrorPhase::Queue, "inference worker is unavailable")` (`src/api.rs:777-783`).
- The sticky fault: `ensure!(self.gpu_fault.is_none(), "CUDA runtime is unavailable after a prior cache snapshot/restore failure: {}", ...)` (`src/model.rs:2061-2065`), set at `src/model.rs:2204`, `2231`, `3419`.

**Suggested fix (bounded).**

1. A `worker_alive: Arc<AtomicBool>` in `ServerState`, cleared by a drop guard next to `CloseOnExit` in
   `schedule_with_flags`; a `gpu_faulted` atomic set wherever `gpu_fault` is set.
2. `/health` answers 503 with a one-line JSON reason when either is set; `/metrics` `health` mirrors it.
3. When the worker exits while the listener still runs, trigger the graceful-shutdown future and return an error
   from `serve`, so the process exits non-zero and `restart: always` brings the engine back.

**Test to add.** In `src/api.rs` tests: a `TestEngine` whose `step_hook` panics; run `schedule` on a thread, then
assert `GET /health` is 503 and that `serve`'s shutdown future resolved. A unit test that a set `gpu_faulted` flag
turns `/health` into 503. The existing `a_panicking_worker_answers_queued_flag_requests` covers only the flag store.

## M1. Metrics-mutex poisoning turns one fault into connection resets

**Failing scenario.** A panic while the scheduler holds `metrics` (inside `record`, `fold`, `finish_tracked`) poisons
the std mutex. From then on:

- every generation request panics at `state.metrics.lock().unwrap()` (`src/api.rs:726`) before any response;
- hyper drops the connection: no JSON error, no `request_errors` line, no 5xx count;
- `/metrics` panics at `src/api.rs:1194`.

**Evidence.**

- `fold` calls engine methods while the lock is held: `E::draft_split(&a.session)`, `E::processed`, `E::restore`,
  `E::share_restored` (`src/api/scheduler.rs:594-662`, called from `record` at `702-716`).
- Sixteen `metrics.lock().unwrap()` sites in `src/api.rs` and `src/api/scheduler.rs`. `RowGuard::drop` already
  tolerates poisoning (`if let Ok(mut m) = self.owner.lock()`, `src/api/live.rs:625-633`); the other sites do not.
- `src/runtime_flags.rs` uses `lock().unwrap_or_else(|e| e.into_inner())` throughout, so the pattern exists.

**Suggested fix.** Replace the sixteen `lock().unwrap()` on `metrics` with a helper `fn lock(m) -> MutexGuard`
using `unwrap_or_else(PoisonError::into_inner)`. The counters are plain integers, so a torn update is harmless. With
H1 fixed, a dead worker is reported by `/health`, not by panicking handlers.

**Test to add.** Poison a `Mutex<Metrics>` from a thread that panics while holding it, then call `post_request` and
the `metrics` handler: both answer (an error JSON or a sample), neither panics.

## M2. Stop sequences match inside the reasoning and inside tool calls

**Failing scenario.** An OpenAI-wire request with the default id (thinking on, `src/chat.rs` `ThinkingDefault::On`)
and `"stop": ["\n\n"]`, a common evaluation-harness setting:

- the first blank line inside the reasoning matches;
- the request ends with empty `content`, the reasoning cut short and `finish_reason: "stop"`.

With tools offered, a stop string that occurs inside a DSML parameter value ends the request in `Phase::Tools`; the
partial call is dropped and the answer reports `stop_sequence`.

**Evidence.**

- `Parser::push` searches the stop list in every phase, not only in `Phase::Text`:
  `let stop = self.stops.iter().filter_map(|x| self.buf.find(x).map(|i| (i, x))).min_by_key(|x| x.0);`
  (`src/chat.rs:1040-1044`), then `stopping` wins over the phase's control marker when it comes first (`1045-1047`).
- On a stop in `Phase::Tools`, `tool_body` is never parsed (`if matches!(self.phase, Phase::Tools) && marker.is_some() && !stopping`, `1074-1077`) and the phase becomes `Done`.
- API.md documents `stop` only as "honoured ... up to 16, each 1-1024 bytes" (`API.md:292`); nothing says it applies
  to the reasoning.
- Existing tests: `split_markers_unicode_and_tool_json` (`src/chat.rs:1140`) has the stop after the calls block
  only. No test puts a stop inside the reasoning or a call.

**Suggested fix.** Decide the contract, then make it explicit:

- either apply stops only in `Phase::Text` (OpenAI and Anthropic define them on the visible output), keeping the
  partial-marker retention for the text phase only;
- or keep today's behaviour (vLLM also matches stops on the raw detokenized text; check before changing) and add a
  row to API.md.

**Test to add.** `Parser::new(true, false, vec!["\n\n".into()])`, push `"a\n\nb</think>c"`: expect
`[Reason("a\n\nb"), Text("c")]` and `stop == None` under the first option. A second case with the stop inside a
`string="true"` parameter value.

## M3. A model DSML slip fails the whole request

**Failing scenario.** At temperature 1 the model emits a tool call whose `string="false"` value is not valid JSON,
or ends (EOS) inside the calls block. The client receives HTTP 500 (non-stream) or an `api_error` event after a
partial stream. Every generated token is discarded, and the failure is counted as an `internal` engine error.

**Evidence.**

- `parse_calls` turns every format deviation into `Err`: `"false" => serde_json::from_str(value).context("invalid DSML JSON value")?`
  (`src/chat.rs:995`), plus the `expected DSML invoke`, `unterminated ...` and `duplicate DSML parameter` cases
  (`968-1012`).
- `Active::consume` propagates it, and an EOS inside the block is an error too:
  `ensure!(!self.parser.incomplete_call() || length, "model produced an unterminated DSML call")` (`src/api.rs:1951-1954`).
- The scheduler records it with `request_errors::record_error(..., ErrorPhase::Decode, &e)`, class `internal`
  (`src/api/scheduler.rs:1084-1087`), and `respond` sends the 500 / error event.

**Suggested fix.** Treat a calls block that does not parse as text:

- emit the raw block as a `Text` delta (the client sees what the model wrote);
- finish with `end_turn` / `stop`;
- log one warning line and count it under a new `/metrics` counter (`tool_parse_failures`), not under
  `request_errors`.

This keeps the response well-formed, and an agent can recover on its next turn. Unchanged for well-formed calls.

**Test to add.** `Parser::new(false, true, vec![])` fed a calls block with `string="false">{bad</｜DSML｜ parameter>`:
expect a `Text` delta containing the block and no `Err`. An api-level test with `TestEngine` emitting that block:
200 with the text, `request_errors.internal` unchanged.

## M4. No header-read timeout, idle timeout or connection cap

**Failing scenario.** A client opens thousands of TCP connections to the port and sends a partial request line or
headers slowly. Authentication runs only after the headers are complete, so this works without a key.

- Each connection keeps a task and up to hyper's default read buffer (about 408 KiB).
- Nothing closes it.
- After authentication a body may also arrive slowly (32 MiB limit, no read timeout).

On `SIGTERM`, graceful shutdown waits for these connections until `stop_grace_period` (4 min) kills the container
(suspected, not exercised).

**Evidence.**

- `serve` uses plain `axum::serve(listener, app)` (`src/api.rs:1490`). In axum 0.8.9 that builds
  `Builder::new(TokioExecutor::new())` with no timer (`axum-0.8.9/src/serve/mod.rs:391`).
- hyper 1.13's 30 s `header_read_timeout` default "Requires a [`Timer`] set by [`Builder::timer`] to take effect"
  (`hyper-1.13.0/src/server/conn/http1.rs:364`); its builder starts with `timer: Time::Empty`.
- The router adds only `DefaultBodyLimit`, the `request_id` middleware and the auth `route_layer`
  (`src/api.rs:1362-1387`): no `TimeoutLayer`, no concurrency limit, no connection cap.

**Suggested fix.** Serve through `hyper_util::server::conn::auto::Builder` with `.timer(TokioTimer::new())` and an
explicit `header_read_timeout` (10 s), or wrap the listener. Add:

- a cap on open connections (a `Semaphore` around `accept`, e.g. 256);
- a body-read deadline (`tower_http::timeout::RequestBodyTimeoutLayer`, 60 s).

Streams are unaffected: the timeouts cover reading the request, not writing the response.

**Test to add.** Over a real socket (as `admin_routes_are_absent_when_disabled` does): send `"GET /health HTTP/1.1\r\n"`
and nothing more; assert the server closes the connection within the configured timeout.

## M5. Open server and unbounded output are the public defaults

**Failing scenario.** A fresh install that follows `deploy/.env.example` leaves `WW_API_KEY=` empty. The engine then
serves every inference route and `/metrics` to anyone who can reach the host:

- host networking (`compose.yml:13`) and `--host 0.0.0.0` (`compose.yml:161`, the CLI default at `src/main.rs:102`);
- an OpenAI-wire request without `max_tokens` may generate up to the remaining window (about 524k tokens), because
  `WW_DEFAULT_MAX_TOKENS` is commented out (`deploy/.env.example:65`). A few such requests occupy the six resident
  slots for hours.

**Evidence.**

- `Wire::OpenAi | Wire::Responses => config.default_max_tokens.unwrap_or(room)` (`src/api.rs:497-501`).
- The open server is only warned about: `eprintln!("warning: OPEN SERVER on {addr}: ...")` (`src/api.rs:1413-1418`).
- Documented: API.md "Auth" and "Limits" (`API.md:50`, `API.md:611`). The behaviour is intended; the defaults are the
  issue. `/admin/flags` is correctly off on an open server (`src/runtime_flags.rs:434-439`).

**Suggested fix.**

- Without a key, bind `127.0.0.1` unless `WW_ALLOW_OPEN=1` (or refuse `0.0.0.0`), keeping the warning.
- Ship `WW_DEFAULT_MAX_TOKENS=65536` uncommented in `.env.example` / `compose.yml`, the value the benchmark workstation
  uses.

**Test to add.** `ApiConfig`/`serve` unit test: no key + `0.0.0.0` without the opt-in fails or rebinds; a
`tools/test_*` check that `compose.yml` sets a default output cap.

## M6. Cancellation accounting is inconsistent

**Failing scenario.** Three ways a client goes away, three different records:

| Path | Log line | `/metrics` `request_errors` | Row phase in `requests[]` |
|---|---|---|---|
| Disconnect noticed at the top of the scheduler loop (`refresh`) | none | not counted | `done` |
| Stream reader stalled for 3 s (`WRITE_TIMEOUT`) | none | not counted | `done` |
| Disconnect noticed while a step's events are sent | `request error ... class=internal: client disconnected` | `internal` +1 | `done` |

An operator who watches `request_errors.internal` (the dashboard does) sees engine faults that are client aborts.
Aborted requests look completed in `requests[]` (only `requests_completed` differs).

**Evidence.**

- `EventChannel::send` returns `Err(anyhow!("client disconnected"))` on a closed channel (`src/api.rs:595`). It
  propagates out of `consume`, and the scheduler records every `Err` via `record_error`, whose class is `internal`
  unless the text says "out of memory" (`src/api/scheduler.rs:1084-1087`, `src/api/request_errors.rs:74-76`).
- `refresh` failures just drop the slot: `if slot.as_mut().is_some_and(|a| !refresh(a)) { *slot = None; }`
  (`src/api/scheduler.rs:818-822`).
- The dropped `RowGuard` finishes the row as done: `row.phase = Phase::Done` (`src/api/live.rs:338-340`).

**Suggested fix.**

- Add `Class::Cancelled` (not part of the error total) and a `Phase::Cancelled` row phase.
- Map the "client disconnected" and "client stopped reading" errors to it.
- Have `RowGuard::drop` (the abort path) mark the row cancelled, and log one line for write-timeout drops.

**Test to add.** A `TestEngine` streaming test that drops the receiver between steps and another that drops it
inside a multi-token step: both leave `request_errors.internal` unchanged and the row phase `cancelled`.
`slow_stream_pauses_only_its_own_session` and `backed_up_stream_expires_without_waiting_on_the_compute_thread` cover
the slot release but not the accounting.

## Low findings

| Id | Scenario and fix |
|---|---|
| L1 | `{"model": "<1 MB>"}` or `"role": "<30 MB>"` is echoed into the 4xx body and logged whole by `request_errors::record` (one line per request). Fix: truncate echoed values (ModelNotFound, `tool_choice`, role, content type) to ~200 characters, and cap `line()` text |
| L2 | Engine errors reach clients verbatim (`wire.error(500, &format!("{e:#}"))`, the streamed `api_error` / `response.failed`). They contain CUDA text and the `gpu_fault` message, not keys or file paths in the paths read. Fix: generic message + `request-id`; the full chain stays in the log line |
| L3 | `parse_admin_flags(None)` is `true` on a keyed server, so the inference key also changes engine flags. Behind LiteLLM that is the master key only, acceptable; a direct multi-user deployment is not. Fix: optional `WW_ADMIN_KEY` (falls back to the API key) |
| L4 | `bearer == Some(key)` is a short-circuiting compare. Remote timing recovery is impractical but the fix is one line: compare with `subtle::ConstantTimeEq` or a fixed-time loop |
| L5 | Tokenizer slots = `max(WW_MAX_LIVE_SEQS, 8)` = 32. A burst of 50 simultaneous long prompts gets about 18 immediate 429s although the intake holds 64 (32 live + 32 queued). `count_tokens` takes the same permits. Documented in API.md "Limits". Fix: `Retry-After: 1` on both 429s; a separate small semaphore for `count_tokens` |
| L6 | `prefix_donor = input.tools \|\| input.requested.unwrap_or(DEFAULT_MAX_TOKENS) <= 512` uses the Anthropic default for OpenAI requests whose real default is the window (prefix-wait heuristic only, no output change). The Anthropic usage object is written twice (`anthropic_usage` and the reordered `message_delta` copy). Fix: use `input.max_tokens`; build the delta usage from one helper |

## Negative results

Checked and found sound (verified by reading):

- **Client-input panics.** 288 `unwrap`/`expect` matches in the listed files; 249 are in tests. The 39 production
  sites in `api.rs`, `api/scheduler.rs`, `api/live.rs` and `chat.rs` guard invariants the code establishes itself
  (server-built JSON, `Some` slots, a checked array). Every mutable `Value` index targets a server-built object.
  Malformed shapes, wrong types, empty or huge fields, invalid UTF-8 (serde rejects it), negative or absurd
  `max_tokens`, unknown model ids, bad tool schemas and deep nesting (serde's 128 limit) all return 400/404/413.
  Prompt text is encoded without the added vocabulary, so control-token literals in user text stay text.
  `partial_marker_len` cuts only at character boundaries.
- **Locks.** No lock-order cycle. The HTTP side holds `metrics` only for constant-time work. The scheduler never
  calls the engine's step under it. `RowGuard::drop` takes the lock, and no site drops a guard while holding it. The
  runtime-flag store's two mutexes are never held together with `metrics`. The inference thread's
  `Handle::block_on` runs off the runtime's workers; the tokenizer runs on `spawn_blocking`.
- **Per-request state is bounded.**
  - The rows table holds at most intake + live rows; the finished ring holds 16.
  - Own-output: 8 queued replays and 64 conversations.
  - `EventChannel::pending` holds at most one step's events. Post-finish drains time out after 3 s per event.
  - Restore tickets and queue pins drop with their job.
  - A cancelled job is removed from `waiting` at the next loop top.
- **Disconnects.** Non-stream (`oneshot` closed) and stream (receiver dropped) cancellations free the slot at the next
  step boundary; `Preparing` guards are RAII on every early return.
- **Admission.** FIFO over new and suspended work, one eviction per cooldown, the per-row suspend backoff and the
  intake budget behave as documented. `twelve_live_requests_take_fair_prefill_and_decode_quanta_across_both_tiers`
  covers the rotation.

## Status (2026-12-13): H1, M1, M6, L4 fixed

Fixed on branch `fix/api-liveness` (not merged when written). M2–M5 belong to a separate fix; L1–L3, L5, L6 are out
of scope.

Tests live in `src/api/liveness_tests.rs` unless named otherwise.

**H1** (`src/api/liveness.rs`):

- The scheduler marks the engine down when its thread panics or exits, or when `Model::gpu_fault` is set.
- `GET /health` then answers 503 `{"status":"down","reason":...}`; `/metrics` `health` mirrors it.
- A panic answers every request the thread holds (resident, waiting, queued) with an error. Once down, every new
  request gets 503.
- `WW_FAULT_EXIT_SECONDS` (default 30; 0 = report only) after the fault the listener stops and `serve` returns an
  error, so the process exits non-zero.
- Tests: `api::liveness::tests` (3), `a_panicking_worker_turns_health_503_and_answers_every_request`,
  `a_gpu_fault_refuses_queued_requests_with_engine_down`.

**M1:**

- Every `metrics` lock goes through `lock_metrics`: a poisoned lock is recovered (`into_inner`, `clear_poison`, one
  log line).
- A `catch_panic` layer turns a panicking handler into a logged JSON 500 in the wire's shape.
- Tests: `a_poisoned_metrics_lock_does_not_break_later_requests`, `a_panicking_handler_answers_a_json_500`.

**M6:**

- `ClientGone` (disconnected, stopped reading) is never recorded as a request error.
- Every point that notices a departed client counts it under the new `/metrics` counter `requests_cancelled`, logs
  one `request cancelled` line, folds the last progress and ends the row in the new phase `cancelled`. ww-top
  treats `cancelled` like `done`.
- Tests: `a_disconnect_between_steps_is_a_cancellation`, `a_disconnect_during_a_step_is_a_cancellation`,
  `a_stream_not_read_for_the_write_timeout_is_a_cancellation`, `a_disconnect_before_admission_is_a_cancellation`.

**L4:** `key_matches` compares both headers, each over every byte of the longer value, with the length folded into
the accumulator. Test: `key_compare_matches_only_the_exact_key`.

The same branch fixes ops review M7 and runtime review R3 ([ops review](code-review-ops-2026-12-13.md),
[runtime review](code-review-runtime-2026-12-13.md)).

## Status 2026-12-13: M2, M3, M4 fixed; M5 documented (branch `fix/api-request-semantics`)

Appended record; the findings above are unchanged. The same branch fixes the
[ops review](code-review-ops-2026-12-13.md)'s H4 (the same defect as M2 and M3) and M12. L3 was dropped from scope
(Low findings are out of scope).

| Id | Status | Change |
|---|---|---|
| M2 | fixed | `Parser::push` searches stops in the answer phase only. A match that reaches into the calls-block marker belongs to the marker; one that could still be the marker's start is held back. Rule: API.md "Stop sequences" |
| M3 | fixed | A calls block that does not parse, or is still open at end of sequence, becomes answer text (raw). The answer ends `stop` / `end_turn`; `/metrics` `tool_call_parse_failures`; one warning line per request. A block cut by the output limit is still dropped |
| M4 | fixed | Connection layer `src/api/http_server.rs`: `WW_HTTP_HEADER_TIMEOUT_S` 30, `WW_HTTP_IDLE_TIMEOUT_S` 600, `WW_HTTP_MAX_CONNECTIONS` 1024, `/metrics` `http`. No deadline while a request is in flight: the engine has no request timeout of its own |
| M5 | documented | Engine defaults unchanged. `deploy/.env.example` sets `WW_DEFAULT_MAX_TOKENS=65536` and asks for a key; README, setup and API.md "Auth" state the consequences; the boot warning names the missing output cap |
| ops M12 | fixed | `responses_request` carries `seed`, `stop` / `stop_sequences`, `n`, `chat_template_kwargs`, `reasoning_effort`, `thinking`, `response_format`, validated as on chat completions |

M4 uses hyper 1.13 (`http1`) and hyper-util 0.1.21 directly. Both were already in `Cargo.lock` through axum, so no new
crate was added.

Tests added:

- M2: `chat::tests::stop_sequences_apply_to_the_answer_only`; in `api::semantics_tests`,
  `a_stop_inside_the_reasoning_is_not_triggered_on_any_wire`,
  `a_stop_in_the_answer_ends_it_with_the_reasoning_complete_on_every_wire` and
  `a_stop_inside_a_tool_call_is_not_triggered_on_any_wire`.
- M3: `chat::tests::malformed_or_unterminated_tool_calls_are_returned_as_text`;
  `api::semantics_tests::a_malformed_or_unterminated_tool_call_is_answer_text_on_every_wire` (OpenAI, DeepSeek route,
  Anthropic, Responses; stream and non-stream).
- M4: `api::http_server::tests`: a slow header is dropped; a stream and an 800 ms first byte outlive a 200 ms idle
  timeout; an idle keep-alive connection and a stalled body are closed; the connection cap; limit parsing and the
  deadline rules.
- M5: `api::semantics_tests::the_open_server_warning_names_the_output_cap`.
- ops M12: `chat::tests::responses_carries_the_common_fields`;
  `api::semantics_tests::responses_honours_seed_stop_n_and_chat_template_kwargs`.

Results on the branch (CPU only, 2026-12-13):

- `cargo test --release --locked --features recipe-prefill,flashinfer-prefill`: engine 807 passed, 127 ignored;
  the other test binaries 6 and 14 passed.
- Python suite: 380 tests, 5 skipped, 1 failure that is already on `main`. `test_ww_env` flags the pre-rename
  names quoted in the ops review note, not this change.

Recommendation (M5, not applied): bind `127.0.0.1` when no key is set, unless an explicit opt-in such as
`WW_ALLOW_OPEN=1` is given. Also make 65536 the engine's own OpenAI-wire default. Both change behaviour for existing
installations, so they need an owner decision and a CHANGELOG entry.

Behaviour changes to note for clients:

- A stop that used to cut the reasoning now waits for the answer.
- A malformed tool call answers 200 with the text instead of 500.
- Responses requests with an invalid `seed`, `n` or `stop` now get 400 instead of being ignored.
