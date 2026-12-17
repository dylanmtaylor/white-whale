# White Whale HTTP API

The single reference for the engine's HTTP endpoints, for client authors and harness writers.

- **Sources:** everything below comes from `src/api.rs`, `src/chat.rs` and `src/api/scheduler.rs`, or from captures of the scripted test engine (`tests/fixtures/api/`, checked against fresh captures by `cargo test`).
- **Related:** every variable and flag is in [CONFIGURATION.md](CONFIGURATION.md); serving behaviour (prefix cache, KV offload) in [docs/serving.md](docs/serving.md).

## Overview

One server speaks three wires on one port (default `8001`). Harnesses can use it directly, without LiteLLM.

| Wire | Paths | Typical clients |
|---|---|---|
| Anthropic Messages | `/v1/messages`, `/anthropic/v1/messages` (+ `/count_tokens`) | Claude Code, Anthropic SDK, LiteLLM's `anthropic/` route |
| OpenAI Chat Completions | `/v1/chat/completions`, `/chat/completions` | opencode, Pi, omp, OpenAI SDK, DeepSeek SDK, LiteLLM's `openai/` and `deepseek/` routes |
| OpenAI Responses | `/v1/responses`, `/responses` | Codex (`wire_api = "responses"`), OpenAI SDK |

Base URL per client (server on `127.0.0.1:8001`):

| Client | Base URL setting | Requests go to |
|---|---|---|
| Anthropic SDK, Claude Code | `http://127.0.0.1:8001` | `/v1/messages` |
| Anthropic SDK, DeepSeek style | `http://127.0.0.1:8001/anthropic` | `/anthropic/v1/messages` |
| OpenAI SDK, Codex, opencode, Pi, omp | `http://127.0.0.1:8001/v1` | `/v1/chat/completions`, `/v1/responses` |
| DeepSeek SDK / OpenAI SDK, DeepSeek style | `http://127.0.0.1:8001` | `/chat/completions`, `/models` |

### Served model id and aliases

- `WW_MODEL_ID` sets the served id; default `DeepSeek V4.1 Flash`. The legacy `--served-model-name` flag sets the same value; when both are set and differ, the flag wins and the boot log warns.
- `WW_MODEL_ALIASES` adds accepted ids, comma-separated. Unset means `deepseek-flash,deepseek-v4-flash,deepseek-chat,deepseek-reasoner`; empty means no aliases.
- `WW_MODEL_ALIASES=*` accepts any model id. `*` is never listed by `/v1/models`.
- Every response echoes the id the request sent (`model` field), not the canonical id.
- An id that is neither served nor an alias gets HTTP 404 (see [Errors](#errors)); a missing `model` gets HTTP 400.
- Two aliases change the thinking default:

| Requested id | Thinking |
|---|---|
| `deepseek-chat` | Off, unless the request enables it: `thinking.type` `enabled`/`adaptive`, or `chat_template_kwargs.thinking` / `enable_thinking` `true` |
| `deepseek-reasoner` | Always on (a `disabled` request is ignored) |
| Any other id | On, unless the request disables it (see [Thinking and effort](#thinking-and-effort)) |

The boot log line reads `serving "<id>" (aliases: ...) on <addr> (engine: White Whale; api key: required|none (open server))`.

## Auth

Two modes, chosen at boot:

| Mode | When | Behaviour |
|---|---|---|
| Open | `WW_API_KEY`, `DSV41_API_KEY` (deprecated) and `LITELLM_MASTER_KEY` all unset or empty | Every route answers without credentials; `Authorization` / `x-api-key` headers are ignored |
| Key required | The first non-empty of `WW_API_KEY`, `DSV41_API_KEY`, `LITELLM_MASTER_KEY` | Every route except `/health` needs `Authorization: Bearer <key>` or `x-api-key: <key>`; otherwise HTTP 401 |

- The 401 body uses the path's wire shape with `type: "authentication_error"`.
- An open server answers anyone who can reach the port: `serve` binds `0.0.0.0` by default (host networking in the compose files), and the boot log warns `OPEN SERVER on 0.0.0.0:...`. Set a key, or bind `--host 127.0.0.1`.
- Open server consequences, when `WW_DEFAULT_MAX_TOKENS` is also unset (the engine default): any client can send an OpenAI-wire request without `max_tokens` that generates up to the whole window (~524k tokens), and a few of them hold every GPU slot for hours. The boot warning says which cap applies.
- Recommended for any host: a key (`WW_API_KEY`) and `WW_DEFAULT_MAX_TOKENS=65536`. `deploy/.env.example` sets the cap and asks for the key; the engine defaults stay unchanged, so existing installations keep their behaviour ([code review M5](docs/notes/code-review-api-2026-12-13.md#m5-open-server-and-unbounded-output-are-the-public-defaults)).
- `/metrics` (read-only counters) stays reachable without a key on an open server.

### Admin routes

`/admin/flags` changes engine flags at runtime, so it follows the auth mode:

| `WW_ADMIN_FLAGS` | Key required | Open server |
|---|---|---|
| unset | enabled | **disabled** (404) |
| `1` | enabled | enabled (explicit opt-in) |
| `0` | disabled (404) | disabled (404) |

The boot log line is one of `admin flags: enabled (key required)`, `admin flags: enabled (OPEN SERVER, explicit WW_ADMIN_FLAGS=1)` or `admin flags: disabled`.
- `GET /admin/flags` (and `/metrics` `runtime_flags`) answers `{"flags": {name: live value}, "boot": {name: boot value}, "switchable": [...], "generation": n}`: `boot` is the environment at boot (what `POST /admin/flags/reset` returns to), `""` = unset in both maps; `generation` counts the applied changes.
- The compose files pass `${WW_API_KEY:-${LITELLM_MASTER_KEY:-}}`, so an empty key in `deploy/.env` means an open server.
- The benchmark workstation takes its key from the bridged env file ([workstation](docs/workstation.md#start-and-stop)), so that installation stays key-protected.
- The benchmark harness (`load_key`, `tools/ww_env.py client_key`) sends no key when none is configured, and fails only if the server answers an unauthenticated `GET /v1/models` with 401.

## Endpoints

`router()` in `src/api.rs` serves exactly these routes; `cargo test` fails if a route is missing here.

| Method | Path | Same as | Wire | Auth | Streaming | Notes |
|---|---|---|---|---|---|---|
| POST | `/v1/messages` | | Anthropic | key mode | `stream: true` | Messages |
| POST | `/anthropic/v1/messages` | `/v1/messages` | Anthropic | key mode | `stream: true` | DeepSeek's Anthropic path |
| POST | `/v1/messages/count_tokens` | | Anthropic | key mode | no | `{"input_tokens": n}` for the fully rendered prompt |
| POST | `/anthropic/v1/messages/count_tokens` | `/v1/messages/count_tokens` | Anthropic | key mode | no | |
| POST | `/v1/chat/completions` | | OpenAI | key mode | `stream: true` | Chat Completions |
| POST | `/chat/completions` | `/v1/chat/completions` | OpenAI | key mode | `stream: true` | DeepSeek / opencode path |
| POST | `/v1/responses` | | Responses | key mode | `stream: true` | Stateless Responses |
| POST | `/responses` | `/v1/responses` | Responses | key mode | `stream: true` | |
| GET | `/v1/models` | | both | key mode | no | Canonical id, then aliases |
| GET | `/models` | `/v1/models` | both | key mode | no | |
| GET | `/anthropic/v1/models` | `/v1/models` | both | key mode | no | |
| GET | `/v1/models/{id}` | | both | key mode | no | One entry, or 404 `model_not_found` |
| GET | `/models/{id}` | `/v1/models/{id}` | both | key mode | no | |
| GET | `/anthropic/v1/models/{id}` | `/v1/models/{id}` | both | key mode | no | 404 in the Anthropic shape |
| GET | `/metrics` | | - | key mode | no | Counters, per-request rows, step times (JSON; see [`/metrics`](#metrics)) |
| GET | `/admin/flags` | | - | key mode | no | See [Admin routes](#admin-routes) ([runtime flags](docs/notes/runtime-flags-2026-12-07.md)) |
| POST | `/admin/flags` | | - | key mode | no | See [Admin routes](#admin-routes) |
| POST | `/admin/flags/reset` | | - | key mode | no | See [Admin routes](#admin-routes) |
| GET | `/health` | | - | never | no | Empty 200 while the engine serves; 503 otherwise, see [Health](#health) |

- Unknown paths get a JSON 404 and wrong methods a JSON 405, both in the path's wire shape.
- A handler that panics answers a JSON 500 in its wire's shape, not a reset connection. A panic after a stream's
  headers were sent cannot become a 500: the connection closes without an error event.
- Wire by path: `/anthropic/...` and `/v1/messages...` are Anthropic; `/v1/responses...` and `/responses...` are Responses; everything else is OpenAI.
- Every response carries `request-id` and `x-request-id` (same value, `req_<hex>`).

### Health

`GET /health` (no key) tells readiness and liveness apart; the Compose healthcheck, `tools/ww up` and `tools/ww status`
read it.

| State | Answer | Other routes |
|---|---|---|
| Starting: the port is bound before the model loads | 503 `{"status":"starting","phase":"loading","progress":35,"step":"hot set"}`, then `"phase":"warming"` during warm-up; `progress` and `step` [below](#boot-progress) | 503 in the path's wire shape, `retry-after: 5`, before any key check (nothing is served yet, so a missing key is not a 401 until the engine serves) |
| Serving | 200, empty body | As documented |
| Down: the inference thread panicked or exited while serving, a lasting GPU fault (a failed [DSpark](docs/glossary.md#dspark) snapshot or restore with a sticky CUDA error), a sticky CUDA error after a failed step, admission or resume, or a step hang (below) | 503 `{"status":"down","reason":"..."}` | Generation routes 503 (`engine is down: <reason>`); requests in flight end with a 500 or the wire's error event |

- A port that is already taken fails the boot at once, before the model loads.

#### Boot progress

While starting, `/health` carries how far the boot is; the boot log prints the same number.

| Field | Type | Meaning |
|---|---|---|
| `progress` | integer 0–99 | Percent of the expected boot time done; never moves back. 100 is not reported here: the engine then serves (200) |
| `step` | string | The current boot step, one of the table below |

| `step` | Work | Weight (share of a production boot) |
|---|---|---|
| `weights` | Pack check, tokenizer, weight mapping, settings | 3 % |
| `cold plan` | `WW_COLD_PLAN`: pinned host copies of the cold experts (counted per expert) | 26 % |
| `hot set` | `WW_HOT_PIN`: the other experts uploaded to their GPU (counted per expert) | 46 % |
| `runtime` | Dense contexts, embedding table, prefix tier | 1 % |
| `warm-up prompt` | `WW_WARMUP`: the synthetic boot prompt (counted per token) | 19 % |
| `warm-up decode` | `WW_WARMUP_DECODE`: single-session decode, then the concurrent wave | 5 % |

- The weights are the steps' shares of a production boot on the workstation (2026-12-16, 1214 pack, 86 s from the
  bind to serving), so the percentage moves about linearly in time. A cold page cache makes the expert steps longer.
- A step the boot does not run (no cold plan, no hot pin, no warm-up) leaves the total; the percentage jumps forward.
- The log line: `boot: 35% (hot set 3,680/10,460 experts, 41 s, about 70 s left)`, one per 5 %, at most one every 2 s,
  plus the first line and `boot: 100% (ready, 86 s)` just before `serving ...`. The estimate left is the elapsed
  time scaled by the remaining share.
- `WW_FAULT_EXIT_SECONDS` (default 30, [CONFIGURATION.md](CONFIGURATION.md)) after going down, the listener stops
  and the process exits non-zero, so `restart: always` restarts the engine.
  - 0 keeps it up and only reports.
  - That includes a step hang: with 0 the engine stays down and refuses admissions until it is stopped.
    It is never restarted on its own (the benchmark harness's hang captures rely on that).
- **Step hang:** the engine goes down when no inference step completes for `WW_STEP_HANG_S` while a request is
  admitted or queued.
  - An admission or a resume also counts as progress. Default 300 s; 0 = off. The reason is `step hang: ...`.
  - It catches a thread blocked in the driver without an error.
  - An idle engine, a decode-graph recording, boot and warm-up never count.
  - The longest legitimate gap measured is 8.4 s per step in production
    ([API pass 3, Q2](docs/notes/code-review-api-pass3-2026-12-13.md#q2-fixed-the-step-watchdog)).
  - `/metrics` shows `step_hang_s`, `last_step_age_s` and `step_stall_s`.
- Before that exit, open connections get 10 s to finish and the inference thread up to 30 s to end, so the
  [prefix tier](docs/glossary.md#prefix-tier) writes its pending persists; a thread stuck in a faulted device is
  not waited for longer.
- When the thread is still busy after those 30 s (stuck in the driver):
  - the prefix tier's parked and pending disk writes are written host-only for up to 20 s; only writes still
    pending after that are lost (their temporary files are removed at the next boot);
  - the process then ends with `_exit(1)` after flushing its logs: no exit handlers and no CUDA runtime teardown,
    which could block on a lock the stuck thread holds and keep the container from exiting and restarting.
- A thread that ended takes the normal exit (since 2026-12-13,
  [API pass 2, N3](docs/notes/code-review-api-pass2-2026-12-13.md#n3-the-fault-exit-with-a-busy-worker-runs-process-exit-teardown)).
- A bad `WW_FAULT_EXIT_SECONDS` (or any serving setting read after the load) fails the boot before the model loads.
- A stop (SIGTERM or SIGINT: `tools/ww down`, `docker stop`) is no fault, exit code 0:
  - open requests get `WW_SHUTDOWN_DRAIN_S` (default 120 s) to finish, then the remaining connections are closed;
    a second signal during the drain shortens the rest to 5 s ([Limits](#limits));
  - the inference thread then gets the same bounded end as on a fault: up to 30 s to finish (the prefix tier
    flushes), else the 20 s host-only flush and `_exit(0)`, logged as `stop with a stuck inference thread`. The
    whole stop stays within about 175 s, below Compose's 4 min grace
    ([API pass 3, Q1](docs/notes/code-review-api-pass3-2026-12-13.md#q1-fixed-the-bounded-stop));
  - a fault that begins during the drain takes the fault exit (exit 1).
- A fault that survives a restart (a broken card) repeats the cycle: one full model load, 503 `down`, exit. Docker
  restarts at once each time (its back-off resets after 10 s of running), so `ww status` and the logs show it.
- Request errors that are not sticky CUDA errors (an out-of-memory the scratch recovery could not absorb, a cached
  DSpark state that fails validation) fail only their request; `/health` stays 200.
- `/metrics` `health` mirrors the down state (`{status: 503, ok: false, reason}`).

### `/v1/models`

One body satisfies both SDKs (`tests/fixtures/api/models.json`, aliases trimmed):

```json
{"object":"list","data":[{"id":"DeepSeek V4.1 Flash","object":"model","created":0,"owned_by":"local","type":"model","created_at":"1970-01-01T00:00:00Z","display_name":"DeepSeek V4.1 Flash"}, ...],"has_more":false,"first_id":"DeepSeek V4.1 Flash","last_id":"deepseek-reasoner"}
```

- Once the model is open, every entry (list and single) also carries `metadata.model_pack`: the object `/metrics` `model_pack` reports ([below](#metrics)). The ids do not change.

### `/metrics`

One JSON object, read-only, no engine call.

- **Contents:** the scheduler, swap, prefix, decode-path and error counters, the runtime flag snapshot (`runtime_flags`), and the dashboard blocks below (`ww-top`, [docs/dashboard.md](docs/dashboard.md)).
- **Kind:** **C** = cumulative since boot, **G** = gauge.
- **Stability:** fields are only ever added; blocks marked "while on" appear only while their flag is set.
- **Checks:** the dashboard fields are checked for presence and type by `api::context_tests::metrics_dashboard_fields_have_the_documented_types`, and `ww-top/tests/fixtures/metrics-engine.json` is a sample from this serializer.

**Totals (top level)**

| Field | Type | Kind | Meaning |
|---|---|---|---|
| `generated_tokens` | u64 | C | Committed output tokens, thinking included (end-of-sequence counted as in `usage`) |
| `prompt_tokens` | u64 | C | Prompt rows prefilled (restored prefix rows are in `prefix_reused_tokens`, not here) |
| `reasoning_tokens` | u64 | C | Output tokens emitted inside thinking segments |
| `requests_completed` | u64 | C | Requests answered without an error (`requests_started` counts admissions) |
| `requests_cancelled` | u64 | C | Requests whose client went away: a closed connection (before admission, between steps or while a step's events were sent) or a stream not read for 3 s. Not errors: never in `request_errors`; one `request cancelled` log line each |
| `draft_proposed`, `draft_accepted` | u64 | C | Speculative draft tokens proposed / accepted (learned + lookup) |
| `spec` | object | C / G | `learned`, `lookup` (C): `{proposed, accepted, rounds}` per proposal source since boot (the `speculative source=` log lines' counts; `learned + lookup` = `draft_proposed` / `draft_accepted`); `step` (G): the same two for the last engine step alone |
| `health` | object | G | What `GET /health` answers, so one poll covers both: `{status: 200, ok: true}`, or `{status: 503, ok: false, reason}` once the engine is down ([Health](#health)) |
| `ttft_ms_sum`, `ttft_count` | f64, u64 | C | Arrival (request headers received, before body read, JSON parse and tokenization) to the first committed output token, summed over `ttft_count` requests |
| `uptime_s` | f64 | G | Since the engine started serving (the listener is bound earlier, at process start; [Health](#health)) |
| `boot_time_s` | f64 | | Process start to serving (checkpoint open, warm-up) |
| `step_hang_s` | u64 | G | `WW_STEP_HANG_S`, the step watchdog's bound (0 = off; [Health](#health)) |
| `last_step_age_s` | f64 or null | G | Seconds since the scheduler's last engine call (step, admission, resume) returned; null before the first |
| `step_stall_s` | f64 | G | The gap the step watchdog counts now: 0 with no request pending or during a decode-graph recording |
| `build` | object | | `engine`, `version` (crate), `revision` (`WW_BUILD_REVISION`, set by the images; else the build's `git rev-parse`; else `unknown`), `image_label` (`WW_IMAGE_TAG`, null when unset) |
| `image` | object | | `label`, `revision`: the same values under the names `ww-top` reads |
| `model_pack` | object | | The model pack the boot checked ([1214 pack note](docs/notes/pack-1214-2026-12-14.md#pack-check)): `pack` (`1214`), `repo`, `base`, `base_revision` (from `config.json`), `fingerprint` (SHA-256 hex of `config.json` and the safetensors index, also in the prefix-tier key). Absent before the model is open |

Totals and the request rows are folded in at the scheduler's existing `record()` calls (around every step), so a sample can trail the stream by one step; a request's last step is folded in when it ends. A cancelled request's progress is folded in when the cancellation is noticed.

**`requests[]`** (absent with `WW_METRICS_REQUESTS=0`): every request from arrival (queued) until it ends, then the last 16 finished ones. In-flight rows first (by arrival), then finished rows (oldest first).

| Field | Type | Meaning |
|---|---|---|
| `id` | string | The response's `request-id` header value |
| `wire` | string | `anthropic`, `openai`, `responses` |
| `model_id` | string | The model id as requested |
| `phase` | string | The request's state; the values are listed under the table |
| `started_at` | u64 | Arrival (request headers received), unix ms |
| `prepare_ms` | f64 | Arrival to the request being queued: body read, JSON parse, chat template, tokenization (part of `ttft_ms`) |
| `context_tokens` | u64 | Prompt + generated tokens |
| `prompt_tokens`, `prompt_tokens_done` | u64 | Prompt length; rows processed (restored + prefilled; the whole prompt once decoding) |
| `generated_tokens`, `reasoning_tokens` | u64 | As the totals, this request |
| `ttft_ms` | f64 or null | Arrival to the first committed output token (includes `prepare_ms` and the queue wait); null until then |
| `tok_s_recent` | f64 | Engine-computed EWMA of committed tokens/s, time constant 2 s, decayed to the read time; 0 when done |
| `steps` | u64 | Engine steps this request ran in |
| `accepted_draft_tokens`, `proposed_draft_tokens` | u64 | Speculative decoding, this request |
| `restored_prefix_tokens` | u64 | Prompt tokens restored from the prefix tier at admission |
| `own_output_wait_ms` | f64 or null | `WW_IDLE_OWN_OUTPUT`: how long the request waited, before its admission, for an own-output replay step in flight (the model thread admits only between steps); null when it did not wait |
| `decode_ms` | f64 or null | Ms from the first generated token to the last (to the latest step while generating), resident time only: spans swapped out (`phase` `swapped`) are not counted; null until the first token. Average decode tok/s = `generated_tokens / (decode_ms / 1000)` |
| `restore_kind` | string | The request's last prefix restore: `none`, `grid`, `turn`, `own-output-exact`, `own-output-kv`, `share` (a `WW_PREFIX_SHARE` restore from a leader, also after an admission restore) or `exact` (a legacy checkpoint: `pow2`, `last_compute`, `last_prefix`, or any restore with `WW_PREFIX_GRID` off) |
| `restore_label` | string | The engine log's `prefix grid restore=` label (`grid`, `pow2`, `last_compute`, `last_prefix`, `turn`, `own-output-exact`, `own-output-kv`); `share`, `exact` (grid off: no line) or `none` otherwise |
| `restore_rows` | u64 | The `rows_saved` of the request's restore log lines, summed: the rows counted by `prefix_grid` (`rows_saved`, `turn_rows_saved`), `own_output` (`restore_exact_rows_saved`, `kv_restore_rows_saved`) and `prefix_share`; 0 for `exact` and `none` |
| `restore_disk_ms` | f64, absent | The admission restore's disk read, read + checksum (ms): on the scheduler thread, or in a `WW_PREFIX_RESTORE_ASYNC` reader before the admission; absent when the restore read no file (RAM hit, miss, none) |
| `restore_wait_ms` | f64, absent | `WW_PREFIX_RESTORE_ASYNC`: queue entry to the landing of the request's disk read (ms), the admission wait it caused; absent without an asynchronous read |
| `client_tag` | string or null | `metadata.user_id`, else `user` (first 64 characters). Null on an open server (no key: `/metrics` answers anyone) unless `WW_METRICS_CLIENT_TAG=1`; a keyed server publishes it unless `WW_METRICS_CLIENT_TAG=0` |
| `thinking_temperature` | f64 or null | The thinking segment's temperature in effect (the request field, else `WW_THINKING_TEMPERATURE`; see [Thinking temperature](#thinking-temperature)); null when off or when the request does not think |
| `think_style` | string or null | The reasoning style in effect, `none` or `terse` (the request field, else `WW_THINK_STYLE`; see [Reasoning style](#reasoning-style)); null when the request does not think |
| `finished_at` | u64 or null | Unix ms; null while in flight |

`phase` values:

- `queued`: intake or waiting.
- `prefill`, `decode`.
- `draining`: resident, its stream is backed up (the client has not read the buffered events).
- `swapped`: suspended to the swap tier.
- `done`.
- `cancelled`: finished because its client went away (`requests_cancelled`).
- Finished rows are `done` or `cancelled` (since 2026-12-13). A consumer that tells live from finished rows tests
  `finished_at`, not `phase == "done"`.

**`step_time_ms`**: the wall clock of the last 256 scheduler steps (`engine.step`, prompt chunks included), host `Instant` only (no device sync, so no flag gates it).

| Field | Type | Meaning |
|---|---|---|
| `window_steps` | u64 | Ring size (256) |
| `steps_in_window` | u64 | Steps in the ring now |
| `p50`, `p95`, `max`, `mean` | f64 or null | Over the ring (nearest-rank percentiles); null before the first step |
| `forward_ms_p50`, `forward_ms_p95` | f64 or null | Target forward of the last 256 decode steps; null unless `WW_STEP_TIMING=1` |
| `histogram.bounds_ms` | f64[] | Bucket upper bounds: 5, 10, 20, 50, 100, 200, 500 |
| `histogram.counts` | u64[] | C: steps per bucket since boot, one more entry than `bounds_ms` (the last is `+Inf`) |

**`expert_cache`**: the [expert cache](docs/glossary.md#expert-cache), in full-expert units throughout.

- Hits and misses are host-side lookups of full (decode-format) slots in two places:
  - `acquire_for_group`: a resident slot is a hit, an upload a miss. [TP2](docs/glossary.md#tp2) prompt rank
    shards and [cold-plan](docs/glossary.md#cold-plan) experts served from pinned host memory count as neither.
  - The deferred bookkeeping of `WW_RESIDENT_DISPATCH` layers: a resident slot is a hit, an expert the device read
    from its pinned copy a miss.
- Per-device counters on their own cache lines (each TP2 rank thread writes its own), relaxed atomics, no device sync.

| Field | Type | Kind | Meaning |
|---|---|---|---|
| `hits`, `misses` | u64 | C | Full-slot lookups |
| `evictions` | u64 | C | Slots evicted (`remove_victim`, any format) |
| `resident_experts` | u64 | G | Resident bytes in full-slot equivalents (`resident_bytes / SLOT_BYTES`, rank shards by size), summed over devices |
| `capacity` | u64 | G | The `WW_MOE_CACHE_GIB` budget in full slots, summed over devices; the budget keeps `resident_experts` <= `capacity` unless `WW_MOE_CACHE_ADAPTIVE=1` grew the cache (`above_budget`) |
| `above_budget` | u64 | G | Full slots resident above the `WW_MOE_CACHE_GIB` budget (`WW_MOE_CACHE_ADAPTIVE=1`), summed over devices; 0 with the flag off |
| `capacity_free_mib` | u64 | G | Free VRAM in MiB that each device's last full-slot capacity check measured before any reclaim, summed over devices: the room the adaptive cap can grow into beyond headroom + reserve (details under the table) |
| `cold_from_cache` | u64 | C | Cold-plan experts of wide (>= 128-row, host-descriptor) prompt groups run from a resident full slot (`WW_COLD_RESIDENT_FIRST=1`; a peek, counted neither as hit nor miss), summed over devices |
| `cold_from_host` | u64 | C | Cold-plan experts of wide prompt groups read from their pinned host copy through the cold ring (13.3 MB each over PCIe) |
| `cold_host_resident` | u64 | C | Of `cold_from_host`, those whose expert had a resident slot copy (counted only with `WW_COLD_RESIDENT_FIRST=probe`): the share `=1` would serve from VRAM |

`capacity_free_mib` details:

- It is the driver's free bytes.
- Pooled slot slack is added only when the cache budget counts it: `WW_POOL_SLACK_FREE=1` or
  `WW_ASYNC_TRANSIENTS=1`, neither set in production.
- With `WW_MEMINFO_CACHE` it can be the step's estimate.

**`prefix_tier`** (the prefix store, not the live swap tier `swap.*`)

| Field | Type | Kind | Meaning |
|---|---|---|---|
| `ram_bytes`, `ram_capacity` | u64 | G | RAM tier bytes and `WW_PREFIX_RAM_MIB` |
| `disk_bytes`, `disk_capacity` | u64 | G | Snapshot files in the disk tier and `WW_PREFIX_DISK_MIB` (0 when the disk tier is off); updated at boot and on every disk store |
| `snapshots_legacy`, `snapshots_grid` | u64 | G | Disk files by class (`<hex>.kv`, `g1-*.kv`; both share the LRU) |
| `restores`, `restore_tokens` | u64 | C | Target snapshots restored at admission (RAM + disk) and their tokens |
| `stores` | u64 | C | Snapshot entries saved (targets and DSpark sidecars) |
| `tmp_files_removed` | u64 | C | Temp files (`.tmp*`) of disk stores a killed process interrupted, removed from the tier directory at boot or at a later trim |

**`prefix_restore_async`** (present when `WW_PREFIX_RESTORE_ASYNC` is set, at boot or at runtime, or a read started; [CONFIGURATION.md](CONFIGURATION.md)):

| Field | Type | Kind | Meaning |
|---|---|---|---|
| `enabled`, `readers` | bool, u64 | G | The flag and `WW_PREFIX_RESTORE_READERS` in effect |
| `started`, `joined` | u64 | C | Reads started at queue time; requests that joined a read of the same snapshot already started |
| `landed`, `failed` | u64 | C | Reads that landed verified bytes; reads that failed (size, identity, checksum, I/O): their admissions read synchronously |
| `consumed`, `unused` | u64 | C | Admissions restored from staged bytes; reads whose bytes no admission used (restored deeper from RAM, cancelled, other candidates) |
| `full` | u64 | C | Queue-time reads refused because every slot was busy (retried when one frees) |
| `stale` | u64 | C | Reads that ended after every request naming them was gone: their bytes are dropped, never landed in a newer read of the same snapshot ([review P2](docs/notes/code-review-prefix-2026-12-13.md)) |
| `panicked` | u64 | C | Reads that panicked: landed as failed reads, so their admissions read synchronously ([review P10](docs/notes/code-review-prefix-2026-12-13.md)) |
| `sync_reads`, `sync_read_ms` | u64, f64 | C | Disk restores still read on the scheduler thread while the flag was on, and their total ms |
| `read_ms`, `waits`, `wait_ms` | f64, u64, f64 | C | Reader time of the landed reads; admissions that waited for a read and their total wait (queue to landing) |
| `in_flight`, `peak_in_flight` | u64 | G | Reader threads running now / at most |
| `staging_bytes`, `peak_staging_bytes` | u64 | G | Landed bytes held for their admission now / at most (bounded by `readers` images) |

**`prefix_disk_io`** (present when a disk tier is configured or a persist was accepted; `WW_PREFIX_PERSIST_*` and
`WW_PREFIX_DISK_TOUCH_S` in [CONFIGURATION.md](CONFIGURATION.md)):

| Field | Type | Kind | Meaning |
|---|---|---|---|
| `persist_threads`, `persist_queue`, `persist_budget_bytes` | u64 | G | The persist pool bounds in effect: worker threads, writes pending at most, their image bytes at most |
| `disk_touch_s` | u64 | G | `WW_PREFIX_DISK_TOUCH_S` in effect (0 = off) |
| `persist_accepted`, `persist_finished` | u64 | C | Disk writes accepted; writes ended (written, failed or panicked) |
| `persist_refused` | u64 | C | Durable stores not written at once because the pool was full: kept in RAM only and retried from RAM when the pool has room, on the idle tick, at exit and at a fault exit ([review N2](docs/notes/code-review-prefix-pass2-2026-12-13.md)) |
| `persist_deferred_written`, `persist_deferred_dropped` | u64 | C | Refused stores written later from their parked bytes; refused stores lost because their entry left RAM (or never entered it) with the overflow budget full |
| `persist_overflow` | u64 | C | Refused stores whose entry had to leave RAM (or found no room in it), written beyond the pool bounds within a second `WW_PREFIX_PERSIST_MIB` ([review N3](docs/notes/code-review-prefix-pass2-2026-12-13.md)) |
| `persist_failed`, `persist_given_up` | u64 | C | Failed disk writes (ENOSPC, EIO, a read-only file system): the key is RAM-only again and retried after 1, 2 and 4 s; keys left RAM-only after 4 failed writes ([review N4](docs/notes/code-review-prefix-pass2-2026-12-13.md)) |
| `persist_abandoned` | u64 | C | Writes still pending when a fault exit stopped waiting for them (20 s) |
| `trim_skipped` | u64 | C | Snapshot files the disk trim could not remove: skipped by every later trim, still counted against `WW_PREFIX_DISK_MIB` |
| `persist_panicked` | u64 | C | Writes that panicked (their accounting is released) |
| `persist_pending`, `persist_pending_bytes` | u64 | G | Writes waiting or running now, and their image bytes |
| `peak_persist_pending`, `peak_persist_pending_bytes` | u64 | G | The most at once since boot |
| `disk_touches` | u64 | C | RAM hits that refreshed their disk file's modification time (the disk trim is by oldest time) |
| `durable_upgrades` | u64 | C | Durable stores that found their snapshot in RAM as a RAM-only entry (share point, replay image) and wrote it to disk |
| `inflight_durable_upgrades` | u64 | C | Durable stores that found a RAM-only store of the same snapshot still in flight (a share point) and made it durable: it is written when it lands ([review N5](docs/notes/code-review-prefix-pass2-2026-12-13.md)) |

**`decode_fuse_*`** (top level; present while `WW_DECODE_FUSE` is set, at boot or at runtime, or once a decode step ran with it; [CONFIGURATION.md](CONFIGURATION.md)):

| Field | Type | Kind | Meaning |
|---|---|---|---|
| `decode_fuse_mode` | string | G | The groups in effect (`prep,hop,entry` order; empty: off) |
| `decode_fuse_steps` | u64 | C | Decode steps armed with at least one group |
| `decode_fuse_prep_launches`, `decode_fuse_hop_launches`, `decode_fuse_entry_launches` | u64 | C | Launches saved per group (one per joined pair). Per step: divide by `decode_fuse_steps` |
| `decode_fuse_prep_last_step`, `decode_fuse_hop_last_step`, `decode_fuse_entry_last_step` | u64 | G | The same in the last armed step |
| `decode_fuse_declined_capture`, `decode_fuse_declined_grid`, `decode_fuse_declined_path` | u64 | C | Launches left unfused: inside a decode-graph recording; a spin consumer above the residency bound; a path without the fused kernel (or an entry tail not claimed) |

**`decode_moe.resident_dispatch_*`** (always present in the `decode_moe` block; `WW_RESIDENT_DISPATCH`,
[CONFIGURATION.md](CONFIGURATION.md), [note](docs/notes/resident-dispatch-2026-12-13.md)):

| Field | Type | Kind | Meaning |
|---|---|---|---|
| `resident_dispatch` | bool | G | The flag in effect |
| `resident_dispatch_ready` | bool | G | The boot prepared the path (cold plan loaded, cold-copy tables, report rings, kernels); false: every layer declines as `path` |
| `resident_dispatch_layers` | u64 | C | Decode layers run without a route read-back (40 per target step) |
| `resident_dispatch_miss_layers`, `resident_dispatch_miss_routes` | u64 | C | Of those, layers with a routed expert read from its pinned host copy (no VRAM slot on its device), and those routes; counted when the host reads the layer's report |
| `resident_dispatch_promotions` | u64 | C | Copies into a slot started for host-served experts (up to `WW_CPU_PROMOTE` in flight per device) |
| `resident_dispatch_unserved_routes` | u64 | C | Routes with neither a slot nor a pinned copy; must stay 0 (the step fails) |
| `resident_dispatch_blocking_drains` | u64 | C | Times the host waited for a report because 63 were unread |
| `resident_dispatch_declined_graph`, `_path`, `_rows`, `_coverage` | u64 | C | Layers not dispatched while the flag was on: a decode-graph recording or entry; a draft layer, an unprepared boot or a path that needs the routes on the host; more than 384 routes; an expert neither pinned on its device nor in the cold plan |

**`decode_moe.draft_*`** (always present in the `decode_moe` block; the cold plan's optional `draft` list,
[CONFIGURATION.md](CONFIGURATION.md) `WW_COLD_PLAN`, [note](docs/notes/pinned-draft-experts-2026-12-15.md)):

| Field | Type | Kind | Meaning |
|---|---|---|---|
| `draft_pinned_experts`, `draft_pinned_bytes` | u64 | G | Drafter experts with a pinned host copy, and the host RAM it holds (13,315,584 bytes each; 0 without a `draft` list) |
| `draft_uploads_pinned`, `draft_uploads_pageable` | u64 | C | Drafter expert slot uploads (misses, every phase) from a pinned copy (asynchronous) and from the checkpoint mapping (two synchronous pageable copies) |

**`prefix_restore_direct`** (present when `WW_PREFIX_RESTORE_DIRECT` is set, at boot or at runtime, or a direct read ran; [CONFIGURATION.md](CONFIGURATION.md)):

| Field | Type | Kind | Meaning |
|---|---|---|---|
| `enabled`, `chunk_mib`, `hash_threads` | bool, u64, u64 | G | The flag, `WW_PREFIX_RESTORE_CHUNK_MIB` and `WW_PREFIX_RESTORE_HASH_THREADS` in effect |
| `reads`, `bytes`, `read_ms` | u64, u64, f64 | C | `O_DIRECT` snapshot reads that landed verified bytes, their payload bytes and wall time (read + checksum) |
| `failed` | u64 | C | `O_DIRECT` reads that failed (size, identity, checksum, I/O, a reader thread panic); the caller's fallback follows, as for a failed buffered read (see under the table) |
| `fallbacks` | u64 | C | Reads that found `O_DIRECT` unsupported (`EINVAL`) and read buffered; 0 on this workstation's ext4 |

The fallback after a `failed` read:

- an asynchronous read's admission reads again;
- a synchronous restore discards the file after a buffered re-check fails and tries the next shallower snapshot.

**`prefix_queue_pin`** (present when `WW_PREFIX_QUEUE_PIN` is set, at boot or at runtime, or a pin was taken):

| Field | Type | Kind | Meaning |
|---|---|---|---|
| `enabled` | bool | G | The flag in effect |
| `taken`, `released` | u64 | C | Queued requests that pinned their admission's RAM snapshot; pins released (admitted, cancelled) |
| `capped` | u64 | C | Pins refused because the queue pins would hold more than 3/4 of the RAM tier (a snapshot whose store is still in flight counts at its bound, 6 MiB + 2 KiB per token) |
| `evictions_refused` | u64 | C | Inserts into a full RAM tier that found queue-pinned entries there (not victims) |
| `held`, `peak_held` | u64 | G | Requests holding a pin now / at most |

**`queue`**: `depth` (u64, G: the waiting list as of the scheduler's last `record()` plus the intake channel read now; a job moving between the two in that gap is counted 0 or 2 times, a transient +-1), `wait_ms_p50`, `wait_ms_max` (f64 or null: arrival to admission over the last 256 admissions).

**`errors`**: `http_4xx`, `http_5xx` (u64, C: responses by status, every route), `oom_retries` (= `scratch_recoveries`), `context_length_exceeded` (prompt or output budget over the window), `request_errors` (= `request_errors.total`).

**`tool_call_parse_failures`** (u64, C, top level): tool-call blocks the model wrote malformed or left open, returned as answer text ([Tools](#tools)); not part of `request_errors`.

**`tool_calls_dropped_parallel_off`** (u64, C, top level): calls after the first of an answer whose request turned parallel calls off, dropped ([Parallel calls](#parallel-calls)).

**`tool_call_duplicate_params_merged`** (u64, C, top level): parameters an invoke repeated with the same value and `string` flag, used once ([Tools](#tools)); counted only in blocks that parsed.

**`http`** (the connection layer, [Limits](#limits)):

| Field | Type | Kind | Meaning |
|---|---|---|---|
| `connections_open`, `max_connections` | u64 | G | Open connections; the cap (`WW_HTTP_MAX_CONNECTIONS`) |
| `connections_accepted` | u64 | C | Connections accepted |
| `closed_header_timeout` | u64 | C | Closed because the request headers did not arrive in time |
| `closed_idle_timeout` | u64 | C | Kept-alive connections closed after the idle timeout |
| `closed_body_stalled` | u64 | C | Closed because a request body stopped arriving |
| `closed_idle_at_cap` | u64 | C | Kept-alive connections with no request in flight, shut down gracefully because every slot was taken |
| `closed_write_stalled` | u64 | C | Closed because a response write made no progress for `WW_HTTP_WRITE_TIMEOUT_S` (the client stopped reading) |
| `closed_at_shutdown` | u64 | C | Still open when a stop's drain deadline (`WW_SHUTDOWN_DRAIN_S`) passed, closed |

**`gpu[]`** (absent when no device is visible or with `WW_METRICS_GPU=0`): `index` (engine-visible ordinal), `mem_used`, `mem_total` (bytes, `cudaMemGetInfo` on a short-lived thread, cached 1 s; no NVML, so no UUID, utilisation or power: `ww-top` reads those from `nvidia-smi`).

- Its cost under load is **unmeasured**: before relying on it, the next GPU session runs a decode benchmark with and without a 10 Hz `/metrics` poller (A/B, the usual noise band).
- If the poller arm is slower, set `WW_METRICS_GPU=0`.

Cost: the request rows, the rings and the totals are updated under the scheduler's existing metrics lock, at `record()` calls it already makes. None of this changes what is computed or committed.

- **Per step:** about four clock reads (two around the step, one in each `record()` that sees resident requests), one ring write and one histogram increment.
- **Per resident request:** a few integer copies, one slab lookup and one `exp()` (under 1 µs per step in total).
- **Allocation:** nothing allocates per step: rows are created at arrival, the rings are fixed arrays and the finished list reaches its 16 entries once.
- **Expert-cache counters:** one relaxed atomic add per full-slot lookup on a per-device cache line.
- **Reads:** a `/metrics` read holds the lock only to copy (about 3 µs with 80 rows and full rings, `api::live::tests::snapshot_cost`); sorting and rendering happen after.

## Request fields

Fields not listed are ignored without error (for example `metadata`, `top_p`, `top_k`, `logprobs`, `user`, `service_tier`, `cache_control`, `context_management`). Request headers such as `anthropic-version` and `anthropic-beta` are not read.

### Fields common to all wires

| Field | Status | Default | Limit / notes |
|---|---|---|---|
| `model` | honoured | required | Served id or alias, else 404 |
| `stream` | honoured | `false` | Must be a boolean |
| `temperature` | honoured | `1` | 0 to 2; `0` is greedy, and so is any value below 1e-6 ([greedy floor](#sampling)) |
| `seed` | honoured | none | Non-negative integer (else 400): seeds the request's sampling stream (temperature > 0), with or without `WW_SPEC_SAMPLING`; see [Sampling](#sampling) |
| `thinking_temperature` (OpenAI, Responses) / `thinking.temperature` (Anthropic) | honoured | none | 0 to 2 (else 400); the thinking segment's temperature, see [Thinking temperature](#thinking-temperature). The other wire's spelling is ignored |
| `think_style` (all wires) / `thinking.style` (Anthropic) | honoured | `WW_THINK_STYLE` | `"none"` or `"terse"` (else 400): the reasoning-style instruction, see [Reasoning style](#reasoning-style). Anthropic: `thinking.style` wins over a top-level `think_style`; the OpenAI wires ignore `thinking.style` |
| `stop` / `stop_sequences` | honoured | none | String or array; up to 16, each 1-1024 bytes. Applies to the visible answer only, see [Stop sequences](#stop-sequences) |
| `n` | honoured | `1` | Only `1` |
| `tools` | honoured | none | Function tools only, see [Tools](#tools) |
| `tool_choice` | honoured | `auto` | `auto`, `none`, `required` / `any`, a named tool (every wire's spelling); see [Forced tool choice](#forced-tool-choice) |
| `parallel_tool_calls` (OpenAI, Responses) / `tool_choice.disable_parallel_tool_use` (Anthropic) | honoured | parallel | Boolean (else 400); off keeps the first call of the answer, see [Parallel calls](#parallel-calls) |
| `response_format` | honoured | text | `json_object`, or `json_schema` (`json_schema.schema` added to the system prompt; not enforced by a grammar) |
| `chat_template_kwargs` | honoured | none | `thinking` / `enable_thinking` (bool), `reasoning_effort`, `drop_thinking` |
| `reasoning_effort`, `output_config.effort` | honoured | `75` budget | See [Thinking and effort](#thinking-and-effort) |
| `thinking` | honoured | on | `type`: `disabled` turns thinking off; Anthropic also reads `temperature` and `style` (above); `budget_tokens` is ignored |

### Anthropic Messages

| Field | Status | Default | Notes |
|---|---|---|---|
| `max_tokens` | honoured | `4096` | Positive integer; capped at the remaining window |
| `system` | honoured | none | String or text blocks; a leading `x-anthropic-billing-header` line is stripped |
| `messages[].content` blocks | honoured | | `text`, `thinking`, `tool_use`, `tool_result` (string or blocks) |
| `image`, `document` blocks | replaced | | Text `[image omitted: text-only server]` / `[document omitted: text-only server]`, also inside `tool_result` |
| `redacted_thinking` blocks | dropped | | |
| `server_tool_use`, `*_tool_result` (server) blocks | replaced | | Short note: `[server tool call omitted: <name>]`, `[server tool result omitted: <type>]` |
| `role: "system"` inside `messages` | honoured | | Rendered in place (see [What LiteLLM adds](#what-litellm-adds)) |

### OpenAI Chat Completions

| Field | Status | Default | Notes |
|---|---|---|---|
| `max_completion_tokens`, `max_tokens` | honoured | remaining window | The first non-null wins; `WW_DEFAULT_MAX_TOKENS` caps the default |
| `messages[].role` | honoured | | `system`, `developer`, `user`, `assistant`, `tool` |
| `content` parts | honoured | | `text`, `input_text`, `output_text`; `image_url` / `input_image` / `file` become placeholders |
| assistant `reasoning_content` / `reasoning` | honoured | | Previous thinking, kept per [thinking retention](#thinking-and-effort) |
| assistant `tool_calls`, tool `tool_call_id` | honoured | | Arguments as JSON string or object |
| `stream_options.include_usage` | honoured | `false` | Adds a final usage chunk |

### OpenAI Responses

The request is converted to the chat form above (`chat::responses_request`); nothing is stored.

- The [fields common to all wires](#fields-common-to-all-wires) are honoured and validated as on chat completions: `seed`, `stop` / `stop_sequences`, `n`, `chat_template_kwargs`, `reasoning_effort`, `thinking`, `response_format` (since 2026-12-13, [ops review M12](docs/notes/code-review-ops-2026-12-13.md#m12-responses-wire-drops-documented-fields); before, they were dropped without an error).
- `stop` is an extension: the OpenAI Responses API has no such field.
- `reasoning.effort` wins over a top-level `reasoning_effort`, and `text.format` over `response_format`.

| Field | Status | Default | Notes |
|---|---|---|---|
| `input` | honoured | required | String (one user message) or items |
| `instructions` | honoured | none | First system message |
| `max_output_tokens` | honoured | remaining window | `WW_DEFAULT_MAX_TOKENS` caps the default |
| `reasoning.effort` | honoured | `75` budget | Same mapping as `reasoning_effort` |
| `reasoning.summary` | ignored | | Summaries are always empty |
| `tools[type=function]` | honoured | | `name`, `description`, `parameters`; `strict` ignored |
| `tool_choice` | honoured | `auto` | As on chat completions, plus `{"type":"function","name":...}`; `allowed_tools` and hosted-tool choices get a 400 |
| `parallel_tool_calls` | honoured | `true` | See [Parallel calls](#parallel-calls) |
| `text.format` | honoured | text | `json_object`, `json_schema` (`schema`) |
| `previous_response_id` | rejected | | 400: the server stores no responses |
| `store`, `include`, `prompt_cache_key`, `text.verbosity`, `metadata`, `truncation`, `background` | ignored | | |

Input items:

| Item | Becomes |
|---|---|
| `message` (or an item with `role` and no `type`) | A message of that role; `input_text` / `output_text` / `refusal` text, `input_image` / `input_file` placeholders |
| `reasoning` | Thinking of the following assistant turn (`content[].text`, else `summary[].text`) |
| assistant `message`, `function_call` | One assistant turn (consecutive items merge) |
| `function_call_output` | A tool result for `call_id` (string or text parts) |
| `item_reference` | 400 (no stored items) |
| any other type | 400 naming the type |

## Thinking and effort

- Thinking is on by default. It turns off with `thinking.type: "disabled"`, `chat_template_kwargs.thinking: false`, or effort `none` (alias rules above win).
- The effort comes from `chat_template_kwargs.reasoning_effort`, else `reasoning_effort`, else `output_config.effort` (Responses: `reasoning.effort`).
- The engine puts a `Reasoning Effort: <budget>` line into the system prompt when thinking:

| Effort value | Budget (1-100) |
|---|---|
| absent / `null` | 75 |
| `minimal`, `low` | 50 |
| `medium`, `high`, `xhigh` | 75 |
| `max`, `ultra` | 100 |
| integer 1-100 | that number |
| `none` | thinking off |
| anything else | 400 `unsupported reasoning effort` |

- Thinking retention in history: previous reasoning is rendered only after the last user message, unless the request has tools or sets `chat_template_kwargs.drop_thinking: false`; then all of it is kept.
- Output: Anthropic `thinking` blocks (empty `signature`), OpenAI `reasoning_content`, Responses `reasoning` items with `content[].type = "reasoning_text"`, empty `summary`, no `encrypted_content`.

### Sampling

`temperature` > 0 samples every token from the target's softmax(logits / temperature) over the full vocabulary (`top_p` / `top_k` are ignored); `0` is greedy. Speculative drafts never change what is sampled: a draft token is committed only as a valid sample of the target.

- **Greedy floor:** a `temperature` or thinking temperature (request field or `WW_THINKING_TEMPERATURE`) below 1e-6 is treated as `0` (greedy) on every wire.
  - At such a value sampling already picks the argmax, except between logits less than ~3e-5 apart (the Gumbel noise is at most 16.6 x the temperature). There, greedy now takes the lower id.
  - A tiny positive value used to overflow the `WW_SPEC_SAMPLING` verifier ([code review F2](docs/notes/code-review-native-2026-12-13.md#f2-spec-sampling-verifier-follows-the-drafter-at-a-tiny-temperature)).
- **Default acceptance:** a draft token x is accepted when the target's own draw equals it (probability p(x)).
- **`WW_SPEC_SAMPLING=1`** (runtime-switchable, default off): the learned [drafter](docs/glossary.md#drafter) instead *samples* its chain from its own distribution q and each token is accepted with probability min(1, p(x)/q(x)), a rejection committing a draw from norm(max(0, p - q)) (speculative sampling, Leviathan et al. 2023).
  - Tokens are still distributed exactly as p, but a position is accepted with probability sum min(p, q), so more draft tokens survive on high-entropy text (thinking, prose).
  - Greedy requests are byte-identical with the flag on; sampled outputs differ from the flag-off path (both are valid samples).
- **`seed`** (a non-negative integer, else 400) makes a sampled request reproducible given the same logits, with the flag on or off (without it the stream is seeded from entropy, as before).
- **`WW_SPEC_SAMPLING_ADAPTIVE_TAU`** (runtime-switchable, unset = off) makes the draft adaptive.
  - At each draft position where the drafter's max probability max q (at the draft temperature T × `WW_SPEC_SAMPLING_DRAFT_TEMP`) is at least the threshold it drafts its argmax instead (verified as a point-mass draft, accepted with probability p(argmax)); elsewhere it samples from q as above.
  - The choice depends only on q, so tokens stay distributed exactly as p.
- **`WW_SPEC_VERIFY_SPLIT=<blocks per row>`** (runtime-switchable, default off) spreads the verification of each row over that many GPU blocks. **`WW_SPEC_SAMPLING_DEVICE=1`** (runtime-switchable, default off) keeps the sampled draft ids on the GPU until the host needs them. With either, outputs are bit-identical to the default path; only the step time changes.
- **Counters:** `/metrics` `spec_sampling` (`steps`, `proposed`, `accepted`, `residual_resamples`, `fallback_resamples`, and server-wide `adaptive_argmax_positions` / `adaptive_sampled_positions`, counted at proposal time, so rounds later dropped or verified with the plain rule still count) and a `spec_sampling` suffix on the request's `speculative source=learned` log line.
  - Server-wide round-trip counters (`WW_SPEC_SAMPLING_DEVICE`):
    - `host_roundtrips`: blocking draft-id read-backs before the verify forward, one per step with sampled chains when the flag is off;
    - `device_feed_steps`: draws whose ids stayed on the GPU;
    - `device_feed_stalls`: of those, the host waited for the ids at the layer-0 Engram gather (the lookup in the int4 Engram tables, memory-mapped on the host);
    - `device_feed_eager`: sessions resolved before the forward because the step could not take device ids;
    - `verify_split_rounds`: verifications run by the split kernel (`WW_SPEC_VERIFY_SPLIT`).
  - Split-verification normaliser counters (runtime-switchable levers, default off): `verify_hoisted_rounds` and `verify_hoist_declined` (`WW_SPEC_VERIFY_HOIST_Q`: verifications whose q normaliser ran at the draw; draws that could not hoist it), `verify_prefetch_rounds` (`WW_SPEC_VERIFY_PREFETCH`: verifications with a prefetch depth).
- **Design and measurements:** `docs/notes/spec-sampling-2026-12-10.md`.

#### Lenient acceptance (opt-in)

`WW_SPEC_ACCEPT=typical` (default `exact`) replaces the exact verification above with Medusa-style *typical acceptance*. It is set at boot through the environment, which the production profile `deploy/profiles/tp2-prefill.yml` and the harness `override.yml` pass through, or at runtime via `/admin/flags`.

**Outputs are then no longer the model's own distribution**: greedy requests no longer return the target's argmax sequence and sampled requests are no longer samples of p. It is a speed-for-quality trade, off by default, and must pass the quality gates below before any use.

- Rule, per draft position (from the first draft token on; the last committed token is the root):
  - P = softmax(logits / T) of the target at that position, with T = the request temperature (1 for greedy); H is its entropy in nats.
  - The draft token x is accepted iff x equals the target's own token for that position (its argmax, or its sample with the request's seed) **or** P(x) > min(`WW_SPEC_ACCEPT_EPS`, `WW_SPEC_ACCEPT_DELTA` · exp(−H)).
  - Defaults: eps 0.09, delta 0.3.
  - High-entropy positions (prose, planning) accept any token the target finds plausible; peaked positions (code) still need the target's token in practice.
- The first rejected position commits the target's own token and ends the round, as today; when every draft is accepted the target's token after the last draft is committed. An EOS draft is accepted only when the target's own token is EOS.
- Everything the exact rule accepts is still accepted (the target's own token is computed exactly as in `exact` mode), so `typical` commits at least as many drafts per round.
- Scope: learned and lookup chain rounds. While `typical` is on, the learned drafter proposes greedy chains (`WW_SPEC_SAMPLING` drafting is suspended) and the sessions sit out the batched split selection (rows are gathered and verified by one kernel). Tree rounds (`WW_TREE_LOWCONF`) and a round proposed with a sampled chain before a flip stay exact (counted as `exact_fallbacks`).
- With a thinking temperature ([Thinking temperature](#thinking-temperature)): T is the step's effective temperature.
  - A thinking step at 0 is a greedy step: it computes P at T = 1 (the greedy rule), with the argmax as the own token.
  - The `</think>` boundary cut applies to typically accepted chains too: a leniently accepted `</think>` is committed as the round's last token, nothing after it.
  - The counters are taken after the cut.
- `exact` (the default) is today's code path, byte-identical.
- Counters: `/metrics` `spec_accept` (`typical_steps`, `proposed`, `accepted`, `typical_accepted` = drafts accepted only by the lenient rule, `exact_fallbacks`) and a `spec_accept` suffix on the request's first `speculative source=` log line. The boot log names the mode when `typical` is set at boot.
- Gates before using it anywhere (`benchmarks/harness/plans/lenient-accept-bracket.md`): GSM8K-200 at T = 1 with thinking within ±5 points of `exact`, needles at 100k / 400k unchanged, HumanEval-164 not worse, and a readability read of planning outputs. The default stays `exact` whatever the speed result: enabling it is the operator's quality decision.
### Thinking temperature

The thinking segment can sample at its own temperature while the visible answer keeps the request's `temperature` (cooler reasoning keeps more draft tokens: measured 194 tok/s greedy vs ~160 at temperature 1 on planning text).

| Source | Where | Values |
|---|---|---|
| `WW_THINKING_TEMPERATURE` | engine env, runtime-switchable (`POST /admin/flags`) | empty / unset = off; a number in [0, 2]; below 1e-6 = 0 ([greedy floor](#sampling)) |
| `thinking_temperature` | OpenAI Chat Completions and Responses, top level | 0 to 2 (else 400 `invalid_request_error`); below 1e-6 = 0 ([greedy floor](#sampling)) |
| `thinking.temperature` | Anthropic Messages | 0 to 2 (else 400 `invalid_request_error`); below 1e-6 = 0 ([greedy floor](#sampling)) |

- Precedence: the request field, else the flag, else off (the request `temperature` everywhere).
- Semantics: while the request's output is still inside its reasoning (before `</think>`), each step samples at the thinking temperature; afterwards at the request temperature.
  - Everything sampled in the step follows: the target draws and, with `WW_SPEC_SAMPLING=1`, its p and its gate.
  - A thinking step at 0 is greedy and drafts the greedy chain; a sampled one draws its chain at that temperature times `WW_SPEC_SAMPLING_DRAFT_TEMP`.
  - `0` makes the reasoning greedy.
  - A greedy request with a sampled thinking temperature gets its random stream (from `seed`, if set) at its first sampled step.
- Step granularity and the boundary cut: the value is chosen per engine step from this request's output committed so far.
  - While the thinking value differs from the request's, a verified chain (learned or lookup drafts, up to `WW_LOOKUP_K` tokens) that accepts `</think>` is committed only up to and including `</think>`.
  - The accepted drafts after it are dropped (the kept tokens are the same valid samples: a shorter acceptance, as a rejection there would be) and the next step samples the answer at the request temperature.
  - So no visible token is sampled at the thinking value, except in `WW_TREE_LOWCONF` rounds (not cut; at most 2 drafted tokens).
  - The per-request `speculative` log lines end with `thinking_temperature=<t> boundary_cuts=<n>` while a thinking value is in effect.
- An output that never closes its thinking (`</think>` never committed, e.g. a length stop inside the reasoning) is sampled entirely at the thinking value.
- Only this request's output counts: `</think>` in the conversation history (the prompt) does not end the segment.
- `thinking.temperature` is range-checked even with `thinking.type: "disabled"` (and `thinking_temperature` even with thinking off): a bad value is a 400 either way; a valid one has no effect while thinking is off.
- Identity: off (no flag, no field) is byte-identical to a server without this feature; the flag at `0` with a request `temperature` of `0` is the greedy path. Requests without thinking ignore both.
- A runtime flag change applies from the next step of every resident request (never inside a step). `/metrics` `requests[].thinking_temperature` shows the value in effect.
- Not set in the production profile: it changes answers (cooler reasoning can change conclusions), so the default is the user's choice; the bracket plan is `benchmarks/harness/plans/thinking-temperature-bracket.md`.

### Reasoning style

A request that thinks can get a short instruction in front of its system prompt that asks the model to reason in bullets and code fragments instead of prose. The engine default is `none` (prompts unchanged).

- Production setting (`compose.yml`, `deploy/profiles/tp2-prefill.yml`): `none` since 2026-12-11.
- From 2026-12-10 (user decision) to 2026-12-11 this installation's production profile set `terse`; paired runs then showed no effect and it was reverted (ledger "Think-style verification", [CHANGELOG](CHANGELOG.md)).

| Source | Where | Values |
|---|---|---|
| `WW_THINK_STYLE` | engine env, runtime-switchable (`POST /admin/flags`) | empty / unset / `none` = no instruction; `terse` |
| `think_style` | OpenAI Chat Completions and Responses, top level | `"none"` or `"terse"` (else 400 `invalid_request_error`) |
| `thinking.style` | Anthropic Messages (a top-level `think_style` is read too; `thinking.style` wins) | `"none"` or `"terse"` (else 400 `invalid_request_error`) |

- Precedence: the request field, else the flag. Send `"none"` to opt one request out on a terse server (or `"terse"` to opt in on a plain one).
- What is injected with `terse` (verbatim, `tools/think_styles/terse.txt`; the engine compiles this file in and `tools/think_styles.py` reads it, so there is one copy):

  > Reasoning style: when you think, write short bullet points, headings and code fragments, not flowing prose. Keep the plan compact: name the decisions, the files and the steps; do not restate the task, do not narrate, and skip explanations that the code itself makes obvious. Use the same style for any plan you show the user.

- Where: the text, a blank line, then the request's first system prompt (Anthropic `system` after the billing-header strip, the first `system`/`developer` message, Responses `instructions`). Without a system prompt the text becomes the system prompt (in front of the tool schemas when tools are sent). Later system messages are untouched.
- Only when the request thinks: thinking disabled, `reasoning_effort: "none"`, or `deepseek-chat` without enabling thinking renders exactly as with `none`. The field is still validated then.
- No double injection: when the first system prompt already starts with the text, nothing is added.
  - This covers a client that applied the style itself, e.g. `tools/app_build.py --think-style terse`, `QUALITY_THINK_STYLE=terse`, `needles.py --think-style terse`.
  - The check is an exact prefix match on the first system prompt after a leading BOM and whitespace.
  - The text placed anywhere else (later in that prompt, or in a later system message) is not recognised and appears twice.
  - The repo's tools also send `think_style` explicitly (`"none"` for their plain runs), so their prompts do not depend on the server's default.
- Identity: `none` is byte-identical to a server without this feature. `terse` changes the rendered prompt, so greedy outputs and their hashes differ from `none` by design (the benchmark harness pins `WW_THINK_STYLE=none` for its identity arms).
- Prefix cache: the text is part of the prompt, so a terse request's prefix differs from the same request under `none`. The first requests after enabling (or switching) the style miss the stored prefixes for their system prompt once; later turns of the same conversation reuse their prefix as before.
- Measured: the style is a request for a reasoning format, not a speed setting.
  - Paired planning-set runs at temperature 1 (2026-12-10, ledger "Think-style verification") found no change in thinking tokens, thinking share, bullet share or tok/s beyond draw-to-draw noise.
  - Session E's single draw did not reproduce: thinking tokens per task 22.8k to 10.8k, 182 tok/s (`benchmarks/reports/session-e-20261210.md`).
  - Session E's single quality runs: GSM8K 96.5 % (-1), HumanEval 98.2 % (+1.9), needles 5/5.
- Through LiteLLM (`~/llm` proxy; LiteLLM's request transformation checked 2026-12-10 with a recording upstream, then confirmed in the production rollout smoke the same day against the engine's `/metrics` `requests[].think_style`, image `white-whale:e7f7602`, server default `terse`):

  | Route | Client sends | Reaches the engine | `/metrics` think_style (rollout smoke): default / opt-out |
  |---|---|---|---|
  | `openai/`, `deepseek/` (OpenAI-format client) | top-level `think_style` (or inside `extra_body`) | top-level `think_style` (forwarded as a provider-specific parameter) | `terse` / `none` (both routes) |
  | `anthropic/`, OpenAI-format client (`/v1/chat/completions`) | top-level `think_style` | top-level `think_style` on the Anthropic wire (read; [Reasoning style](#reasoning-style) table). `thinking` with an extra `style` key was refused by LiteLLM for an unknown model id (UnsupportedParamsError) | `terse` / `none` |
  | `anthropic/`, Anthropic-format client (`/v1/messages`) | `thinking: {"type": "enabled", "style": "none"}` | `thinking.style` (the `thinking` object is forwarded as is); a top-level `think_style` is dropped | `terse` / `none` |

  Claude Code and omp launched on the workstation's `anthropic/` LiteLLM route showed `terse` (no opt-out field sent).

  Claude Code exposes no field for this, so its users cannot opt out per request (only the server flag applies). Direct clients (no LiteLLM) send the field as in the table above.
- A runtime flag change applies to requests rendered after it (a resident request keeps its prompt). `/metrics` `requests[].think_style` shows the style in effect; the per-request `speculative` log lines end with `think_style=terse` while it applies.

## Tools

- Schemas: OpenAI `{"type":"function","function":{name, description, parameters}}`, Anthropic `{name, description, input_schema}` (`type` absent or `custom`), Responses `{"type":"function", name, description, parameters}`.
- The schemas go into the system prompt; the model answers in DSML, which the server parses into calls.
- `tool_choice`: `auto` (default), `none` (tools are then not rendered), and the forced choices `required` / `any` and a named tool ([Forced tool choice](#forced-tool-choice)).
- Unsupported tool types get HTTP 400 naming the type: Anthropic server tools (`web_search_20250305`, `bash_*`, `text_editor_*`, `code_execution_*`, ...), OpenAI/Responses `web_search`, `custom`, `mcp`, `file_search` and other built-ins.
- `WW_DROP_UNSUPPORTED_TOOLS=1` drops those tools instead; the response then carries `x-ww-dropped-tools: <types>` (absent when nothing was dropped).
- Responses `namespace` tools (Codex 0.173 always sends `multi_agent_v1`) are supported: their nested function tools are rendered under their own names, and a call to one of them comes back as a `function_call` item with `namespace: "<namespace name>"`. They are never dropped.
- Before this server rejected them, Anthropic server tools were rendered as plain functions. Through LiteLLM nothing changes: its web-search interception rewrites `web_search_20250305` into a function tool before the request reaches the engine.
- Call ids: `call-<response id>-<n>` (`n` counts from 0 per response), e.g. `call-msg-6b191f99-6-0`, `call-chatcmpl-6b191f99-2-0`, `call-resp_6b191f99_4-0`.
- Streaming: each call is sent whole once its DSML block closes (arguments in one delta, never split).
- A calls block the model writes malformed (a value that is not JSON, an unbalanced tag) or leaves open at the end of the output is returned as answer text, byte for byte, instead of failing the request (since 2026-12-13, [code review M3](docs/notes/code-review-api-2026-12-13.md#m3-a-model-dsml-slip-fails-the-whole-request)):
  - OpenAI and DeepSeek routes: the raw text in `content`, no `tool_calls` for that block, `finish_reason: "stop"` (or `"tool_calls"` when an earlier block of the same answer parsed);
  - Anthropic: a `text` block, `stop_reason: "end_turn"` (or `"tool_use"` when an earlier block parsed); Responses: a `message` item;
  - the text is answer text for the [stop sequences](#stop-sequences) too: it ends before the first match, with the stop reason;
  - `/metrics` `tool_call_parse_failures` counts such blocks (not `request_errors`), and the server logs one warning line per request; its error names the invoke that failed (`invoke 3 (bash): duplicate DSML parameter timeout with a different value`).
- Repeated parameters (since 2026-12-16): an invoke that writes a parameter twice with the same value (the same text for `string="true"`, the same JSON value for `string="false"`) and the same `string` flag gets that value once; `/metrics` `tool_call_duplicate_params_merged` counts them.
  - DeepSeek's reference parser rejects every repeat; vLLM's DSML parser keeps the last copy without a check.
  - A repeat with another value or another `string` flag fails the block: it is returned as answer text like any malformed block.
- A calls block cut by the output limit is dropped; the answer ends with the length reason.
- Tool results are rendered in the order of the assistant's calls, matched by id.

### Parallel calls

The model writes parallel calls as several `invoke`s in one calls block (the reference format). Verified on every
wire, streamed and not, by `src/api/tool_call_tests.rs`:

| Wire | Several calls come back as |
|---|---|
| OpenAI chat, DeepSeek route | `message.tool_calls`, one entry per invoke in order; streamed, one chunk per call with `index` 0, 1, 2, … |
| Anthropic | One `tool_use` block per invoke; streamed, each block's `content_block_start`, `input_json_delta` and `content_block_stop` come before the next block opens |
| Responses | One `function_call` item per invoke; streamed, each item's events carry its own `output_index` |

- Each call has its own id (`call-<response id>-<n>`); its arguments arrive whole in one delta, never interleaved.
- Re-sent in the next request (the calls in the assistant turn, the results in any order), the calls render as the
  1214 reference encoder renders them, results sorted into call order: goldens `three_parallel_calls_*` in
  `tests/fixtures/encoding/pack-1214-grounding.json`, checked on the OpenAI, Anthropic and Responses shapes.
- One malformed invoke fails its whole block: all its calls come back as text, valid ones included. The warning
  names the invoke that failed (`invoke 3 (bash): …`).
  - Why: the model wrote the calls to run together. Running only the valid ones would hand the harness a partial
    set it takes for the whole turn; as text, the harness and the model see that the turn did not go through.
- `parallel_tool_calls: false` (OpenAI chat, the DeepSeek route, Responses) or Anthropic
  `tool_choice.disable_parallel_tool_use: true`: the first call of the answer is returned and every later call
  (in the same block or a later one) is dropped.
  - The prompt does not change: the reference encoder has no instruction for it, and a different system prompt
    would miss the prefix cache of the conversation. vLLM does the same (`maybe_filter_parallel_tool_calls`).
  - Dropped calls are counted in `/metrics` `tool_calls_dropped_parallel_off`, and the server logs one note line
    per request.

### Forced tool choice

Since 2026-12-16 a forced `tool_choice` is served by seeding the answer: the prompt's assistant turn already starts
with the calls block, and the model continues it. There is no constrained sampler; the seed is plain prompt text.
Before, these choices got a 400.

| Choice | Spellings | The prompt ends in |
|---|---|---|
| Required | `"required"` (OpenAI, Responses), `"any"`, `{"type":"any"}` (Anthropic) | `\n\n<｜DSML｜ calls>\n` |
| Named tool | `{"type":"function","function":{"name":X}}` (OpenAI), `{"type":"function","name":X}` (Responses), `{"type":"tool","name":X}` (Anthropic) | `\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="X">\n` |

- Every spelling is accepted on every wire. The seed is exactly the start of the assistant turn the 1214 reference
  encoder renders for an empty reasoning and one call (goldens `forced_*` in
  `tests/fixtures/encoding/pack-1214-grounding.json`, token ids included).
- Thinking on: the reasoning is closed empty before the seed (`<｜Assistant｜><think></think>` then the calls
  opener), as the reference renders an assistant turn with an empty reasoning. The model does not reason first.
  - Why: the seed is prompt text, so it cannot wait for a reasoning the model has not written yet.
  - The thinking setting still applies to the rest of the prompt (effort line, kept reasoning of earlier turns), so
    the conversation's prefix cache is shared with its unforced requests.
  - Anthropic's own API refuses a forced tool choice with extended thinking; this server serves it without the
    reasoning.
- Thinking off: `<｜Assistant｜></think>` then the calls opener.
- The answer is parsed with the seed as the block's start and returned as usual: calls only, no reasoning, nothing
  of the seed streamed or counted as output.
  - A named tool returns one call, the forced one (later calls are dropped, as with `parallel_tool_calls: false`).
  - Required returns every call the model writes, unless parallel calls are off.
  - A block the model gets wrong is returned as text, seed included ([malformed blocks](#tools)).
  - A forced call cut off by `max_tokens` returns no call and no text (finish reason `length` / `max_tokens`, Responses
    `incomplete`), the same as an unforced call cut off mid-block: give forced calls room for their arguments.
- Errors (400): a named tool that is not in `tools`; a forced choice without tools; any other shape
  (`allowed_tools`, hosted-tool choices).
- `none`: tools are not rendered and DSML in the answer stays text, as before.
- Prefix cache: the seed is part of the prompt tokens, so the snapshot keys cover it like any other prompt text; the
  conversation's prefix up to the generation prompt is shared with its other requests. Own-output reuse
  (`WW_IDLE_OWN_OUTPUT`) predicts nothing for a seeded prompt, since it does not end in a generation prompt.
- Grounding markers (`<｜ref｜>`, `<｜box｜>`, `<｜point｜>`, `<｜polygon｜>` and their closing forms) in assistant content, reasoning and tool-call argument names and values are prompt control tokens, as the 1214 reference encoder renders them; in user text, system prompts and tool results they stay ordinary text ([1214 pack note](docs/notes/pack-1214-2026-12-14.md#prompt-encoding)).

## Streaming events

All streams are SSE. Idle streams get a `:` comment every 15 s (axum `KeepAlive` default). Payloads below are captures from `tests/fixtures/api/` (scripted output: thinking `Let me think.`, text `Hello world.`, one `get_weather` call).

### Anthropic (`anthropic.sse`)

| # | `event:` | Example `data:` |
|---|---|---|
| 1 | `message_start` | `{"type":"message_start","message":{"id":"msg-6b191f99-6","type":"message","role":"assistant","model":"DeepSeek V4.1 Flash","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":167,"output_tokens":0,"cache_read_input_tokens":7,"cache_creation_input_tokens":0}}}` |
| 2 | `ping` | `{"type":"ping"}` |
| 3 | `content_block_start` | `{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}` |
| 4 | `content_block_delta` | `{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Let"}}` |
| 5 | `content_block_stop` | `{"type":"content_block_stop","index":0}` |
| 6 | `content_block_start` | `{"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}` |
| 7 | `content_block_delta` | `{"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Hello"}}` |
| 8 | `content_block_start` (tool) | `{"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"call-msg-6b191f99-6-0","name":"get_weather","input":{}}}` |
| 9 | `content_block_delta` (tool) | `{"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\"city\":\"Paris\"}"}}` |
| 10 | `message_delta` | `{"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},"usage":{"output_tokens":8,"input_tokens":167,"cache_read_input_tokens":7,"cache_creation_input_tokens":0}}` |
| 11 | `message_stop` | `{"type":"message_stop"}` |

Each block closes with `content_block_stop` before the next opens.

### OpenAI Chat Completions (`openai_chat.sse`)

Frames have no `event:` line. Every chunk carries `id`, `object: "chat.completion.chunk"`, `created`, `model`.

| # | `choices[0].delta` / body | Notes |
|---|---|---|
| 1 | `{"role":"assistant","content":""}` | First chunk |
| 2 | `{"reasoning_content":"Let"}` | Thinking |
| 3 | `{"content":"Hello"}` | Text |
| 4 | `{"tool_calls":[{"index":0,"type":"function","id":"call-chatcmpl-6b191f99-2-0","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]}` | Whole call |
| 5 | `{}` with `finish_reason: "tool_calls"` | |
| 6 | `"choices":[]`, `"usage":{"prompt_tokens":174,"completion_tokens":8,"total_tokens":182,"prompt_tokens_details":{"cached_tokens":5},"completion_tokens_details":{"reasoning_tokens":4},"prompt_cache_hit_tokens":5,"prompt_cache_miss_tokens":169}` | Only with `stream_options.include_usage` |
| 7 | `[DONE]` | |

### OpenAI Responses (`responses.sse`)

Each frame has `event: <type>`, and `data` carries `type` and a `sequence_number` counting from 0. There is no `[DONE]`.

| # | Event | Example fields |
|---|---|---|
| 0 | `response.created` | `"response":{"id":"resp_6b191f99_4","object":"response","created_at":1796808601,"status":"in_progress","model":"DeepSeek V4.1 Flash","output":[],"usage":null,"error":null,"incomplete_details":null}` |
| 1 | `response.in_progress` | Same response object |
| 2 | `response.output_item.added` | `"output_index":0,"item":{"id":"rs_6b191f99_4_0","type":"reasoning","summary":[],"content":[]}` |
| 3 | `response.reasoning_text.delta` | `"item_id":"rs_6b191f99_4_0","output_index":0,"content_index":0,"delta":"Let"` |
| 6 | `response.reasoning_text.done` | `"text":"Let me think."` |
| 7 | `response.output_item.done` | Reasoning item with `"content":[{"type":"reasoning_text","text":"Let me think."}]` |
| 8 | `response.output_item.added` | `"item":{"id":"msg_6b191f99_4_1","type":"message","role":"assistant","status":"in_progress","content":[]}` |
| 9 | `response.content_part.added` | `"part":{"type":"output_text","text":"","annotations":[]}` |
| 10 | `response.output_text.delta` | `"item_id":"msg_6b191f99_4_1","output_index":1,"content_index":0,"delta":"Hello","logprobs":[]` |
| 12 | `response.output_text.done` | `"text":"Hello world.","logprobs":[]` |
| 13 | `response.content_part.done` | `"part":{"type":"output_text","text":"Hello world.","annotations":[]}` |
| 14 | `response.output_item.done` | Message item, `status: "completed"` |
| 15 | `response.output_item.added` | `"item":{"id":"fc_6b191f99_4_2","type":"function_call","status":"in_progress","call_id":"call-resp_6b191f99_4-0","name":"get_weather","arguments":""}` |
| 16 | `response.function_call_arguments.delta` | `"item_id":"fc_6b191f99_4_2","output_index":2,"delta":"{\"city\":\"Paris\"}"` |
| 17 | `response.function_call_arguments.done` | `"name":"get_weather","arguments":"{\"city\":\"Paris\"}"` |
| 18 | `response.output_item.done` | Function call item, `status: "completed"` |
| 19 | `response.completed` | Full response: `output` (reasoning, message, function_call items) and `usage` |

- Codex 0.173 (strings in its binary) parses items from `response.output_item.added` / `response.output_item.done`, ends a turn on `response.completed`, and handles `response.created`, `response.failed`, `response.incomplete`, `response.function_call_arguments.*` and the `response.reasoning_summary_*` events (never sent here: summaries are empty).
- `tools/api_conformance.py` replays this stream through the OpenAI SDK's `responses.stream()` parser.
- A response cut by the output limit ends with `response.incomplete` (`status: "incomplete"`, `incomplete_details.reason: "max_output_tokens"`) instead of `response.completed`.

## Usage and stop reasons

| Wire | Fields |
|---|---|
| Anthropic | `input_tokens` = prompt minus cached; `cache_read_input_tokens` = prefix tokens restored from the prefix cache; `cache_creation_input_tokens` = 0; `output_tokens`. In `message_start` (output 0) and in `message_delta` |
| OpenAI | `prompt_tokens` (all), `completion_tokens`, `total_tokens`, `prompt_tokens_details.cached_tokens`, `completion_tokens_details.reasoning_tokens`, `prompt_cache_hit_tokens`, `prompt_cache_miss_tokens` (DeepSeek names) |
| Responses | `input_tokens` (all), `input_tokens_details.cached_tokens`, `output_tokens`, `output_tokens_details.reasoning_tokens`, `total_tokens` |

- Anthropic `input_tokens` is the **uncached** part only: the whole prompt is `input_tokens + cache_read_input_tokens` (a test asserts this with a restored prefix). Through LiteLLM, spend logs therefore price the restored prefix at the cache-read rate.
- Cached = the prefix the scheduler restored at admission (`/metrics` `prefix_reused_tokens` sums the same values).
- Reasoning tokens = generated tokens consumed before thinking ended, including the closing `</think>`.
- Output tokens count every generated token, including an end-of-sequence token.

| Outcome | Anthropic `stop_reason` | OpenAI `finish_reason` | Responses |
|---|---|---|---|
| Model finished | `end_turn` | `stop` | `completed` |
| Tool call(s) | `tool_use` | `tool_calls` | `completed` |
| Output limit | `max_tokens` | `length` | `incomplete`, `max_output_tokens` |
| Stop sequence | `stop_sequence` (+ `stop_sequence`) | `stop` | `completed` |

### Stop sequences

A stop sequence ends only the visible answer (since 2026-12-13, [code review M2](docs/notes/code-review-api-2026-12-13.md#m2-stop-sequences-match-inside-the-reasoning-and-inside-tool-calls)):

| Where the text matches | Effect |
|---|---|
| The answer text | Generation ends before the match; the match is not returned. The reasoning is returned complete, and calls made before the match are kept |
| The reasoning (thinking) | Nothing: the reasoning is not searched |
| A tool call (its DSML block, including the blank line that opens it) | Nothing: the call is parsed and returned |
| A calls block that does not parse, returned as text ([Tools](#tools)) | Ends generation, as in the answer: the text ends before the match |
| Text after a tool-call block | Ends generation, as in the answer |

- This matches what OpenAI and Anthropic clients expect: stops apply to the output they show. vLLM searches the whole detokenized output instead, reasoning included.
- A match that could still be the start of a tool-call block is held back until the block is complete or ruled out, so streamed text never contains a stop sequence.
- A match held back when the output ends (end of sequence or the output limit) ends the answer with the stop reason on every wire.
- `stop_sequences` wins when a request sends both spellings. Two stops matching at the same place: the shorter one is reported.
- A match that begins in answer text already sent and ends inside a calls block (a stop longer than the text before the block) does not fire.

## Errors

| Status | When | Anthropic `error.type` | OpenAI / Responses `error` |
|---|---|---|---|
| 400 | Invalid request, context overflow | `invalid_request_error` | `type: invalid_request_error`; overflow adds `code: context_length_exceeded`, `param` (`messages`, `input`, or the max-tokens field) |
| 401 | Key mode, missing or wrong key | `authentication_error` | `type: authentication_error` |
| 404 | Unknown model id | `not_found_error` | `type: invalid_request_error`, `param: model`, `code: model_not_found` |
| 404 | Unknown path | `not_found_error` | `type: not_found_error` |
| 405 | Wrong method | `invalid_request_error` | `type: invalid_request_error` |
| 413 | Body over 32 MiB | `request_too_large` | `type: request_too_large` |
| 429 | Intake full (see [Limits](#limits)) | `rate_limit_error` | `type: rate_limit_error` |
| 500 | Inference failure (non-streaming) | `api_error` | `type: api_error` |
| 503 | Engine starting or down ([Health](#health)) | `api_error` | `type: api_error` |

Shapes:

- Anthropic: `{"type":"error","error":{"type":"not_found_error","message":"..."}}`
- OpenAI / Responses: `{"error":{"message":"...","type":"invalid_request_error","param":"model","code":"model_not_found"}}`

Context overflow (the rendered prompt plus one output token must fit, and an explicit output budget must not exceed the window):

- Every wire answers JSON 400 before streaming or admission, except a streamed Responses request.
- A streamed Responses request gets HTTP 200 with `response.created` then `response.failed`, `response.error.code = "context_length_exceeded"` (`responses_overflow.sse`); Codex reads that event to compact.
- `count_tokens` still answers with the full count.

Errors after a stream started:

| Wire | Frame |
|---|---|
| Anthropic | `event: error`, `{"type":"error","error":{"type":"api_error","message":"..."}}` |
| OpenAI | `data: {"error":{"type":"api_error","message":"..."}}` then `data: [DONE]` |
| Responses | `event: response.failed`, response `status: "failed"`, `error.code: "server_error"` |

Other request errors (all 400): a final assistant message (`assistant-prefill continuations are unsupported`), a system-only conversation, unknown content or item types, invalid tool arguments in history.

## Limits

| Limit | Value | Source |
|---|---|---|
| Context window (prompt + output) | 524,288 tokens | `--max-context 524288` / `--max-model-len 524288` in the compose files |
| Default output, Anthropic | 4,096 tokens | `DEFAULT_MAX_TOKENS` |
| Default output, OpenAI chat and Responses | Remaining window; `WW_DEFAULT_MAX_TOKENS` caps it | `ApiConfig::default_max_tokens` |
| GPU-resident requests | `WW_MAX_SEQS`, default and maximum 6 | `Limits` |
| Live requests (resident + swapped to RAM/disk) | `WW_MAX_LIVE_SEQS`, default 32, `WW_MAX_SEQS` to 64 | `Limits` |
| Intake queue | `max(WW_MAX_LIVE_SEQS, 8)` = 32 by default | `QUEUE` |
| Requests being tokenized at once | `max(WW_MAX_LIVE_SEQS, 8)` | encoder semaphore |
| Request body | 32 MiB | `BODY_LIMIT` |
| Stop sequences | 16, each 1-1024 bytes | `prepare` |
| Slow reader, per event | The request is cancelled when its stream's buffer is not read for 3 s | `WRITE_TIMEOUT` |
| Slow reader, per connection | 60 s without progress on a response write closes the connection, in flight or not | `WW_HTTP_WRITE_TIMEOUT_S` |
| Request headers | 30 s: from the accept on a new connection, from the next request's first byte on a kept-alive one | `WW_HTTP_HEADER_TIMEOUT_S` |
| Idle connection | 600 s without a request in flight; also a request body that stops arriving for that long | `WW_HTTP_IDLE_TIMEOUT_S` |
| Open connections | 1024; further clients wait in the kernel's accept queue. While every slot is taken, idle kept-alive connections are shut down within ~1 s to free slots | `WW_HTTP_MAX_CONNECTIONS` |
| Stop drain | 120 s for open requests after SIGTERM or SIGINT, then the rest are closed; 5 s after a second signal | `WW_SHUTDOWN_DRAIN_S` |

- 429 `too many pending requests`: every tokenizer slot is busy. 429 `inference queue is full`: the intake queue is full. Neither is retried by the server.
- With no output limit in the request, an OpenAI-wire answer can run to the end of the window. Clients that omit `max_tokens` behind a shared server should get a cap: set `WW_DEFAULT_MAX_TOKENS` (the benchmark workstation uses 65536; `deploy/.env.example` sets it).
- The header and idle deadlines never cut a request in flight: from its complete headers until its response is written, neither applies.
- The engine has no request timeout of its own. A prefill of minutes before the first byte (a 500k-token prompt) and a stream of any length run to the end (since 2026-12-13, [code review M4](docs/notes/code-review-api-2026-12-13.md#m4-no-header-read-timeout-idle-timeout-or-connection-cap)).
- Slow readers meet two limits:
  - the stream's own 3 s limit cancels the generation (`requests_cancelled`) when the client does not take the next events;
  - the write timeout closes the connection when the socket accepts no byte for 60 s. Such a client stopped reading (a suspended process, a sleeping laptop, a dead path). Without the timeout the connection would hold its slot and a stop until the kernel gave up on the peer ([API pass 2, N1](docs/notes/code-review-api-pass2-2026-12-13.md#n1-the-graceful-stop-has-no-drain-or-write-deadline)).
- A stream that keeps reading is never cut by either: the write clock restarts at every accepted byte.
- `0` turns any of the three timeouts off, and `WW_SHUTDOWN_DRAIN_S=0` waits for open requests without a deadline. Keep the drain below the Compose `stop_grace_period` (4 min), or Docker's SIGKILL ends the process before the prefix tier flushes. `/metrics` `http` counts the connections each deadline closed.
- The connection layer runs from the bind on, so the deadlines and the cap also apply while the engine is starting
  ([Health](#health)); a bad `WW_HTTP_*` value fails the boot before the model loads.

### Response headers

| Header | When | Value |
|---|---|---|
| `request-id`, `x-request-id` | Every response | `req_<hex>` |
| `x-ww-effective-max-tokens` | Output budget capped by the window or a default larger than the room | Tokens the request may generate |
| `x-ww-requested-max-tokens` | Same, explicit budget | The requested budget |
| `x-ww-default-max-tokens` | Same, no budget in the request | The default that applied |
| `x-ww-dropped-tools` | `WW_DROP_UNSUPPORTED_TOOLS=1` dropped at least one tool | Comma-separated tool types |

The pre-rename `x-ds4-*` twins of these headers are no longer sent (retired 2026-12-15, [names](docs/names.md)).

## Client recipes

Use the key from `WW_API_KEY` (or the LiteLLM master key on the `~/llm` stack). For an open server any non-empty string works where a client insists on one. Model: the served id or any alias. `tools/ww client claude|codex|pi|omp|opencode` prints each recipe below with this server's URL, key and model ([Operate](docs/operate.md#commands)).

### Claude Code

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8001
export ANTHROPIC_AUTH_TOKEN="$WW_API_KEY"
export ANTHROPIC_MODEL=deepseek-flash
export ANTHROPIC_DEFAULT_OPUS_MODEL=deepseek-flash ANTHROPIC_DEFAULT_SONNET_MODEL=deepseek-flash ANTHROPIC_DEFAULT_HAIKU_MODEL=deepseek-flash
export CLAUDE_CODE_MAX_CONTEXT_TOKENS=524288 CLAUDE_CODE_AUTO_COMPACT_WINDOW=400000
claude
```

- Claude Code's betas (`interleaved-thinking`, `context-management`, `effort`, `prompt-caching-scope`) need nothing: headers are not read, `output_config.effort` is honoured, `context_management` is ignored.
- Web search: Claude Code's server tool is refused with a 400 naming `web_search_20250305`. Start the server with `WW_DROP_UNSUPPORTED_TOOLS=1` to drop it, or go through LiteLLM for SearXNG search.

### Codex

```bash
codex -c model='"deepseek-flash"' -c model_provider='"whitewhale"' \
  -c model_providers.whitewhale.name='"White Whale"' \
  -c model_providers.whitewhale.base_url='"http://127.0.0.1:8001/v1"' \
  -c model_providers.whitewhale.env_key='"WW_API_KEY"' \
  -c model_providers.whitewhale.wire_api='"responses"' \
  -c model_reasoning_summary='"none"' -c web_search='"disabled"' \
  -c model_context_window=524288 -c model_auto_compact_token_limit=400000
```

- `wire_api = "responses"` is required: Codex 0.173 refuses `chat`.
- Keep `web_search = "disabled"`, or Codex sends a hosted `web_search` tool (400, or dropped with `WW_DROP_UNSUPPORTED_TOOLS=1`).
- Leave Codex stateless (the default): `previous_response_id` gets a 400.

### opencode

`@ai-sdk/openai-compatible` provider posting to `{baseURL}chat/completions`:

```json
{"provider":{"whitewhale":{"npm":"@ai-sdk/openai-compatible","options":{"baseURL":"http://127.0.0.1:8001/v1/","apiKey":"{env:WW_API_KEY}"},
  "models":{"deepseek-flash":{"limit":{"context":524288,"output":32768}}}}}}
```

### Pi and omp

- `eval "$(tools/ww client pi)"` / `eval "$(tools/ww client omp)"` load a launch-scoped provider extension:
  - written to `$XDG_CACHE_HOME/white-whale/`, credentials only in the launch environment;
  - OpenAI chat completions on `<base>/v1`, DeepSeek reasoning fields, model `deepseek-flash` (else `WW_MODEL_ID`).
  - The provider settings are those validated on 2026-12-09 with the workstation's launcher. The `tools/ww` lines themselves have not had a live run yet.
- Any other OpenAI chat provider: base `http://127.0.0.1:8001/v1`, model `deepseek-flash`.
- omp forces tool calls in some features ([Forced tool choice](#forced-tool-choice)): a named `respond` call for job
  widget specs and for the eval `completion()` helper with a `schema`, `required` for its memory extraction, a named
  `yield` on a structured subagent's last reminder (omp 18.21.0, read from its sources on 2026-12-16).

### DeepSeek and OpenAI SDKs

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8001", api_key=key)  # DeepSeek style: /chat/completions, /models
r = client.chat.completions.create(model="deepseek-chat", messages=[{"role": "user", "content": "hi"}])
```

```python
import anthropic
client = anthropic.Anthropic(base_url="http://127.0.0.1:8001/anthropic", api_key=key)  # /anthropic/v1/messages
```

### curl

```bash
# The key goes to a header file (mktemp: mode 0600), never onto curl's command line, which every user can read in ps.
AUTH=$(mktemp); printf 'Authorization: Bearer %s\n' "$WW_API_KEY" > "$AUTH"
H=(-H @"$AUTH" -H 'content-type: application/json')   # drop -H @"$AUTH" for an open server
curl -s localhost:8001/v1/chat/completions "${H[@]}" -d '{"model":"deepseek-flash","max_tokens":64,"messages":[{"role":"user","content":"hi"}]}'
curl -s localhost:8001/v1/messages "${H[@]}" -d '{"model":"deepseek-flash","max_tokens":64,"messages":[{"role":"user","content":"hi"}]}'
curl -sN localhost:8001/v1/responses "${H[@]}" -d '{"model":"deepseek-flash","stream":true,"input":"hi","max_output_tokens":64}'
rm -f "$AUTH"
```

## What LiteLLM adds

Going direct skips the `~/llm` LiteLLM proxy (`lite-llm/litellm_config.yaml`, `lite-llm/callbacks/`):

| LiteLLM feature | Direct equivalent |
|---|---|
| Web search: `web_search` tool interception through SearXNG | None; server tools get a 400 or are dropped |
| `mid_system` callback: folds Claude Code's inline `role: "system"` messages into user turns for a stable prompt prefix | None; they render in place as system turns (prefix reuse with Claude Code direct is not measured) |
| `tool_json_compact` callback: strips whitespace from large JSON tool results for DeepSeek | None; results are rendered as sent |
| `effort_clamp` callback: rewrites efforts per model profile | Not needed: profiles cover Qwen / GLM only, and this server accepts every effort in the table above |
| Virtual keys, spend tracking, admin UI, request logs | One optional static key; `/metrics` counters |
| Codex context-error patch (`integrations/litellm-context-errors/`) | Native `context_length_exceeded` on every wire |

## Unsupported

| Feature | Behaviour |
|---|---|
| `tool_choice` `allowed_tools`, hosted-tool choices | 400 (`auto`, `none`, `required` / `any` and named tools are served: [Forced tool choice](#forced-tool-choice)) |
| `n` > 1 | 400 |
| `logprobs`, `top_logprobs` | Ignored |
| `top_p`, `top_k`, `presence_penalty`, `frequency_penalty` | Ignored |
| FIM / `/completions`, `suffix` | No route (404) |
| Assistant prefill / prefix completion | 400 |
| `previous_response_id`, `item_reference`, background responses | 400 (no storage); `background` ignored |
| Images, documents, files | Text placeholders (text-only server) |
| Hosted / server tools | 400, or dropped with `WW_DROP_UNSUPPORTED_TOOLS=1` |
| Claude Code `latest_reminder` and other unknown body fields | Ignored |
| Grammar-constrained JSON output | `response_format` / `text.format` only adds the schema to the prompt |

## Conformance

`tools/api_conformance.py` needs the `openai` and `anthropic` packages; run it through `uv run --no-project --with openai --with anthropic` (the unittest wrapper skips without them).

| Check | Command |
|---|---|
| Router-level wire tests (CPU) | `cargo test --release --features recipe-prefill,flashinfer-prefill api::` |
| Regenerate `tests/fixtures/api/` after an intended shape change | `cargo test ... capture_api_fixtures -- --ignored` |
| Fixtures through the official SDK parsers (CPU) | `uv run --no-project --with openai --with anthropic python tools/api_conformance.py` |
| Same against a live server (GPU session, tiny requests) | `uv run --no-project --with openai --with anthropic python tools/api_conformance.py --base http://127.0.0.1:8001` |

### GPU validation plan (live server, tiny requests)

Validated on 2026-12-09 with `ds4-flash-rs:api-efaf4ca` (`main` efaf4ca; Claude Code 2.1.296, Codex 0.173.0, Pi 1.4.0, omp 19.4.9, opencode 1.18.18): every row passed. The live run of `api_conformance.py` reports two false FAILs, from scripted-only content checks on a live answer without a tool call ([report](benchmarks/reports/direct-api-validation-20261209.md)).

| Check | How |
|---|---|
| SDK shapes on all wires | `tools/api_conformance.py --base http://127.0.0.1:8001` |
| Claude Code direct | `ANTHROPIC_BASE_URL=http://127.0.0.1:8001`, model env vars set to `deepseek-flash`; one turn with a tool call |
| Claude Code WebSearch through LiteLLM | One WebSearch turn via the proxy: its interception rewrites the server tool before the engine, so it must still work |
| Codex direct | The provider block in [Codex](#codex); one `codex exec` turn with a shell call (namespace tools accepted) |
| Pi, omp | `tools/ww client pi`, `tools/ww client omp` (validated with the workstation's equivalent launcher) |
| opencode, DeepSeek SDK | The recipes above |
| LiteLLM unchanged | `anthropic/`, `openai/`, `deepseek/` routes answer as before (`openai/` capped by `WW_DEFAULT_MAX_TOKENS=65536`) |
| Open-server boot | Without a key: boot log `api key: none (open server)`, the `OPEN SERVER` warning, `admin flags: disabled` |
