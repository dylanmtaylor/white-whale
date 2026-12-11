# Live engine dashboard (`white-whale top`)

`white-whale top` is a terminal dashboard for a running White Whale engine. It polls `GET /metrics` (plus `nvidia-smi`)
once per interval and shows capacity, throughput, GPU state, every counter with its rate, and the runtime flags.

- Part of the engine binary, so every image has it. It touches no GPU, CUDA context or model: it runs beside a
  serving engine, from the image without one, or on another machine. The binary still loads the CUDA runtime
  libraries it links (bundled in the `source` image; the host-built image needs the host toolkit mounted, as compose does).
- `ww-top` is the same program as a standalone, CUDA-free binary (`ww-top/`, a library plus a thin `ww-top` bin):
  `ww-top [flags]` = `white-whale top [flags]`, same flags, defaults and output.
- Read-only: it sends `GET /metrics`, `GET /v1/models` (once per connection) and, only when `/metrics` has no
  `runtime_flags` block, `GET /admin/flags`. It never generates load.

## Run

| Where | Command |
|---|---|
| Inside the running engine container | `docker exec -it white-whale white-whale top` |
| Same, through compose (from this checkout) | `docker compose -f compose.yml -f deploy/profiles/tp2-prefill.yml exec white-whale white-whale top` |
| From the image, without the engine container | `docker run --rm -it --network host -e WW_API_KEY white-whale:latest top` (host-built image: add `-v /usr/local/cuda:/usr/local/cuda:ro`; GPU panel: add `--gpus all`) |
| From the host with a host build | `white-whale top --base http://127.0.0.1:8001` (`target/release/white-whale`) |
| Standalone, no CUDA on the machine | `cargo install --path ww-top`, then `ww-top` (or `cargo run -p ww-top -- --base URL` from the checkout) |
| One JSON snapshot (scripts, no terminal needed) | `white-whale top --json` (`docker exec white-whale white-whale top --json`) |
| One frame as plain text | `white-whale top --screen 150x50` |
| Record a CSV time series | `white-whale top --log /tmp/ww-top.csv` (TUI) or `white-whale top --json --log f.csv` (one row) |
| Tests (CPU only) | `cargo test -p ww-top`; the engine side: `tests/engine_top.rs` in the root `cargo test` |

Inside the engine container no flag is needed:

| Setting | How `white-whale top` finds it in the container |
|---|---|
| Engine URL | Compose passes the port as `serve --port ${WW_PORT:-8001}`, not as a variable, so `top` reads it from the `white-whale serve` process in the same container (`/proc/<pid>/cmdline`, only inside a container); `WW_BASE` / `WW_PORT` in the environment still win. `network_mode: host`, so `127.0.0.1` reaches it. |
| Key | The container has it as `LITELLM_MASTER_KEY` (compose maps `WW_API_KEY` to it), the second name of the key order below. |
| GPUs | The NVIDIA runtime renumbers the container's cards from 0 (`NVIDIA_VISIBLE_DEVICES=${WW_GPUS}`), so `top` shows every visible GPU instead of the host default `1,2`. |
| No `nvidia-smi` | Without `nvidia-smi` on `PATH` (an image run without the NVIDIA runtime) the GPU panel is off, as with `--no-gpu`. |
| No terminal | `docker exec` without `-it` (or a pipe): `top` prints one `--screen` frame (`$COLUMNS`x`$LINES`, else 120x40) and a note on stderr instead of starting the live view. `--json` never needs a terminal. |

`docker run <image> top` and `docker run <image> white-whale top` are the same: the image's `ENTRYPOINT` is the binary,
which drops its own name when it arrives as the first argument. Engine flags placed before `top` (`white-whale --model-dir X top`)
are accepted and ignored.

## Flags

The setup variables are the same ones the harness and compose use (CONFIGURATION.md, "Binary CLI flags"); the deprecated legacy-prefixed spellings work as fallbacks.

| Flag | Default | Notes |
|---|---|---|
| `--base URL` | `$WW_BASE`, else `http://127.0.0.1:<port>`: `$WW_PORT`, else (inside a container) the `--port` of the `white-whale serve` process there, else `8001` | Trailing `/` dropped. |
| `--api-key KEY` | first non-empty of `$WW_API_KEY`, `$LITELLM_MASTER_KEY`, `$DSV41_API_KEY`; then the same names in `$WW_ENV_FILE`, else in the file `deploy/.env` names in its `WW_ENV_FILE` line and in `deploy/.env` | Same order as `tools/ww_env.py api_key()`. `--api-key ""` sends no header (an open engine). The header shows only where the key came from. |
| `--interval S` | `1` | 0.1 to 60 s. `+`/`-` change it live (0.25 to 60 s). |
| `--gpus LIST` | every visible GPU inside a container with an NVIDIA device subset, else `$WW_GPUS`, else `1,2` | Passed to `nvidia-smi -i`: indices or UUIDs. |
| `--no-gpu` | off; on when `nvidia-smi` is not on `PATH` | Skips `nvidia-smi` (other machines, containers without the tool). |
| `--json` | off | Two samples one interval apart, prints the snapshot document, exits 0 (1 when the engine was not reachable). |
| `--screen COLSxROWS` | off; the default without a terminal | Same two samples, prints one rendered frame as text, exits. |
| `--log FILE` | off | Appends one CSV row per sample; writes the header when the file is empty. GPU columns follow the GPU list of the first row. |

## Keys

| Key | Action |
|---|---|
| `q`, `Esc`, `Ctrl-C` | Quit |
| `p`, space | Pause polling; resuming restarts the rate baseline (the gap would read as one long interval) |
| `+` / `-` | Double / halve the interval |
| `j` / `k`, arrows, PgUp/PgDn, Home | Scroll the counters table |
| `g` | Show / hide the GPU panel |
| `r` | Reset rate baselines: `avg/s` and the time series restart from the current sample |
| `s` | Save the snapshot document as `ww-top-snapshot-<unix_ms>.json` in the working directory |

## Panels

| Panel | Shows | Source and computation |
|---|---|---|
| Header | Engine name, image label @ revision, model id, uptime, status, base URL, key source, interval; in flight, waiting, req/s, steps/s | `engine`, `image.*`, `uptime_s` (until it exists: time since the first good sample, "watched"); model from `/v1/models` `data[0].id` |
| Status | `CONNECTED`, `DISCONNECTED (reason)` (keeps retrying), `unauthorized: set WW_API_KEY` (401/403), `ERROR (...)` (other status, bad JSON) | HTTP result of `/metrics`; errors also go to the footer |
| Capacity | Bars of used / limit, green < 80 % < yellow < 95 % < red | `resident`/`max_seqs`, `logical_active`/`max_live_seqs`, `swapped`/`max_live_seqs`, `swap.ram_bytes`/`swap.ram_limit_bytes`, `swap.disk_bytes`/`swap.disk_limit_bytes`, `decode_arena_v2.arena_v2_high_water`/`arena_v2_bytes`; proposed rows appear when published: `queue.depth`, `prefix_tier.*`, `expert_cache.resident_experts`/`capacity` |
| GPUs | Per GPU: utilisation, power / limit, SM clock, temperature (yellow ≥ 75 C, red ≥ 85 C), VRAM bar (red > 95 %) | `nvidia-smi --query-gpu=index,uuid,name,utilization.gpu,memory.used,memory.total,power.draw,power.limit,clocks.sm,temperature.gpu --format=csv,noheader,nounits -i <gpus>`; `[N/A]` fields show `n/a`; a missing tool shows the error in the panel |
| Time series | Eight sparklines over the last samples (up to 600), scaled to the window maximum; title = current and max | See "Derived series"; a series not in `/metrics` shows "not in /metrics" |
| Requests | One row per request: id, wire, phase, context (done/total while prefilling), generated, TTFT, recent tok/s, draft acceptance, restored prefix, age, client tag | Proposed `requests[]`; hidden until `/metrics` has the key |
| Step-time histogram | Bars per bucket for steps finished in the last interval (idle: since boot), title p50/p95/max, forward p50/p95 below | Proposed `step_time_ms`; hidden until published |
| Counters | Every numeric `/metrics` leaf (booleans as 0/1): value, change per second over the last interval, mean per second since the baseline | Flattened paths, e.g. `swap.ram_bytes`, `decode_arena_v2.classes[attention].allocs`, `meminfo_cache.real_by_reason[3]`; `*_bytes` values in binary units; rows that moved are cyan |
| Runtime flags | Flag generation, switchable count, every flag value (`(unset)` dimmed) | `/metrics` `runtime_flags`, else `GET /admin/flags`; hidden when neither exists (`WW_ADMIN_FLAGS=0`) |
| Footer | Keys; the last error or action for 10 s | |

## Derived series

All rates come from two consecutive samples: `max(cur - prev, 0) / dt`. A counter that goes backwards (engine
restart) counts as 0 for that interval, never negative. Ratios use interval deltas and are blank when the
denominator did not move.

| Series | Formula | Available (engine at 1ba724ce / with the dashboard schema, `feature/metrics-v2`) |
|---|---|---|
| in flight, waiting | `active`, `waiting` (gauges) | yes |
| req/s | rate of `requests_started` | yes |
| steps/s | rate of `batch_steps` | yes |
| context tok/s (est.) | rate of `processed_tokens`, the live sessions' context (prompt + generated). Tokens of a request that started and finished between two samples are missed. | yes (estimate) |
| prefix reuse tok/s | rate of `prefix_reused_tokens` | yes |
| decode tok/s | rate of `generated_tokens`, else sum of `requests[].tok_s_recent` over decode rows | no / yes |
| prompt tok/s | rate of `prompt_tokens` | no / yes |
| step ms | `step_time_ms.p50`, else `Δ(step_timing.draft_ms_sum + forward_ms_sum + finish_ms_sum) / Δstep_timing.steps` | only with `WW_STEP_TIMING=1` (and only multi-session steps) |
| TTFT | `Δttft_ms_sum / Δttft_count`, else mean `requests[].ttft_ms` | no / yes |
| draft acceptance | `Δdraft_accepted / Δdraft_proposed`, else summed over `requests[]` | no / yes |
| errors/s | rate of `request_errors.total` | yes (JSON and CSV only) |
| arena hit ratio | `Δarena_v2_hits / Δ(hits + fallbacks)` | yes (JSON and CSV only) |
| meminfo hit ratio | `Δqueries_skipped / Δ(skipped + real)` | yes (JSON and CSV only) |
| expert fills/s | rate of `decode_arena.decode_expert_fills` | yes (JSON and CSV only) |
| expert hit ratio | `Δexpert_cache.hits / Δ(hits + misses)` | no / yes |

## What the live `/metrics` exposes (2026-12-09, r82 production)

- Exposed and shown: sequence counts and limits, swap tier bytes and limits, scheduler steps, requests started,
  prefix-reused tokens, the context-token gauge, request errors by class, decode-arena, meminfo-cache,
  hop-fusion, upload-stream, split-argmax and prompt-rebalance counters, speculative widths (`spec_k*`), the runtime
  flags. 223 numeric leaves in total, all in the counters table.
- Not exposed: generated or prompt token counters, TTFT, draft acceptance, per-request state, step-time
  distribution (only cumulative sums under `WW_STEP_TIMING`), expert-cache hits, prefix-tier (not swap-tier)
  occupancy, queue wait, uptime and image revision. The proposal below covers them.
- `feature/metrics-v2` publishes all of them (see the next section for the few differences from the proposal).

## `/metrics` dashboard schema (the contract; implemented in `feature/metrics-v2`)

Status: implemented additively (no existing field renamed or removed) on `feature/metrics-v2`. API.md
[`/metrics`](../API.md#metrics) is the reference for the served fields; the tables below stay the contract `ww-top`
parses. Differences from the original proposal, all handled by `ww-top`:

- `requests[].started_at` is unix **ms** (`finished_at` too); `ww-top` accepts seconds or ms (`metrics::unix_s`).
- `requests[].phase` adds `swapped`, `draining` (resident, its stream backed up) and `done`; the last 16 finished
  requests stay in `requests[]` with `finished_at`. Extra row fields: `prompt_tokens`, `reasoning_tokens`,
  `finished_at`. `context_tokens` = prompt + generated.
- `step_time_ms.window_steps` is 256 (plus `steps_in_window`); `forward_ms_p50`/`p95` need `WW_STEP_TIMING=1`;
  `draft_ms_p50` and `finish_ms_p50` are not published.
- Extra totals: `reasoning_tokens`, `requests_completed`; extra blocks/fields: `build {engine, version, revision,
  image_label}` beside `image {label, revision}`, `prefix_tier.snapshots_legacy`/`snapshots_grid`,
  `errors.request_errors`. TTFT is measured from arrival (not admission).
- `gpu[]` has no `uuid` (no NVML; `cudaMemGetInfo` only) and is absent when no device is visible or with
  `WW_METRICS_GPU=0`. Its cost is unmeasured: the next GPU session must A/B a decode benchmark with and without a
  10 Hz `/metrics` poller before anyone relies on it (API.md, `/metrics`).
- `expert_cache` counts full (decode-format) slots only; `resident_experts` is `resident_bytes / SLOT_BYTES`, so it
  stays at or below `capacity`.
- `requests[].client_tag` is null on an open server unless `WW_METRICS_CLIENT_TAG=1`. Rows add `prepare_ms`
  (arrival to queued); TTFT counts from the arrival of the request headers.
- `WW_METRICS_REQUESTS=0` drops `requests[]`; `WW_IMAGE_TAG` sets the image label; `WW_BUILD_REVISION` (set by the
  images) the revision.

`tests/fixtures/metrics-engine.json` is a sample from the engine's serializer (written by
`api::context_tests::write_ww_top_engine_fixture`; the engine's shape test fails when it goes stale) and is parsed
and rendered by `ww-top`'s tests.

### Original proposal

Every field is optional for `ww-top`: the requests table, the histogram and the extra capacity rows appear as soon
as the engine publishes them. `tests/fixtures/metrics-proposed.json` is the live sample plus every proposed field
(illustrative values) and is what the tests render. Kind: **C** = cumulative counter since boot, **G** = gauge.
"Source today" is a read-only survey of the code at `ad4a6d1`.

### Totals (top level)

| Field | Type | Unit | Kind | Source today / hook |
|---|---|---|---|---|
| `generated_tokens` | u64 | tokens | C | Per session `Session.emitted` (src/model.rs:459); add a global counter next to `requests_started` in `record()` (src/api/scheduler.rs:378) |
| `prompt_tokens` | u64 | tokens | C | Prefill progress `Session.pos` / `processed_tokens()` (src/model.rs:442, 535); count per prefill chunk |
| `draft_proposed`, `draft_accepted` | u64 | tokens | C | Per session `DraftStats` `Counts{proposed, accepted}` (src/model.rs:364-376), private and only logged on drop; add globals in `DraftStats::record` |
| `ttft_ms_sum`, `ttft_count` | f64, u64 | ms, requests | C | TTFT computed at src/model.rs:1692 (`started.elapsed()`) and fed only to `prompt_order::stats::first_token`; measured from admission, not arrival |

### 1. `requests[]` (one object per queued or live request)

| Field | Type | Unit | Kind | Source today / hook |
|---|---|---|---|---|
| `id` | string | | | None until the response: `Output.id` is built in `Output::new` (src/api.rs:798); create it in `post_request` (src/api.rs:363) and keep it on `Job` |
| `wire` | `openai` \| `anthropic` \| `responses` | | | `Job.wire` (src/api.rs:359); `Wire` (src/api.rs:91) has only Anthropic and OpenAi today |
| `model_id` | string | | | Only the constant `MODEL_NAME` (src/api.rs:46); the request's `model` is not stored |
| `phase` | `queued` \| `prefill` \| `decode` \| `draining` | | G | `Session::is_prefill` via `ServingModel::prefill()` (src/api/scheduler.rs:144); queued = `Waiting::New`; swapped = `Waiting::Suspended` (suggest `swapped` as a fifth value); `draining` has no state yet |
| `started_at` | f64 | unix s | | `Session.started` is an `Instant` set at admission (src/model.rs:455, 1211); stamp wall-clock arrival in `post_request` |
| `context_tokens` | u64 | tokens | G | `Session.prompt_len` / `limit` (src/model.rs:442-444) |
| `prompt_tokens_done` | u64 | tokens | G | `Session.pos` / `processed_tokens()` (src/model.rs:535) |
| `generated_tokens` | u64 | tokens | C | `Session.emitted` (src/model.rs:459) |
| `ttft_ms` | f64 or null | ms | | src/model.rs:1692; null until the first token |
| `tok_s_recent` | f64 | tokens/s | G | None; engine-computed over the last ~2 s from per-session results in `Model::step_batch` (src/model.rs ~1480-1700) |
| `steps` | u64 | steps | C | None; same hook |
| `accepted_draft_tokens`, `proposed_draft_tokens` | u64 | tokens | C | `Session.stats: DraftStats` (src/model.rs:451) |
| `restored_prefix_tokens` | u64 | tokens | | `Session.reused` (src/model.rs:453); the scheduler adds it to `prefix_reused_tokens` (src/api/scheduler.rs:572, 590) |
| `client_tag` | string or null | | | None: `metadata.user_id` and `user` are never read; parse in `prepare()` (src/api.rs:157) into `Prepared` |

### 2. `step_time_ms`

| Field | Type | Unit | Kind | Source today / hook |
|---|---|---|---|---|
| `window_steps` | u64 | steps | G | Size of the ring buffer the percentiles cover (suggest 512) |
| `p50`, `p95`, `max`, `mean` | f64 | ms | G (window) | None: `step_timing::Stats` (src/model.rs:242) has only cumulative sums, only with `WW_STEP_TIMING`, only for 2+ session steps; add a ring buffer in `step_timing::step()` (src/model.rs:271) |
| `forward_ms_p50`, `forward_ms_p95`, `draft_ms_p50`, `finish_ms_p50` | f64 | ms | G (window) | Phase timers at src/model.rs:1616 (draft), 2140 (forward), 2164 (finish) |
| `histogram.bounds_ms` | f64[] | ms | | Bucket upper bounds, ascending (suggest 5, 10, 20, 50, 100, 200, 500) |
| `histogram.counts` | u64[] | steps | C | One more entry than `bounds_ms` (last = `+Inf`); cumulative so clients can diff any interval |

### 3. `expert_cache`

| Field | Type | Unit | Kind | Source today / hook |
|---|---|---|---|---|
| `hits`, `misses` | u64 | lookups | C | None; `DeviceCache::touch` (src/moe.rs:2610): `Some` = hit, `None` = miss |
| `evictions` | u64 | experts | C | None; `slots.remove` (src/moe.rs:1067, 2156), `evict_reservation_slot` (:2084); the local `evicted` (:1239) is only logged |
| `resident_experts` | u64 | experts | G | `resident_slots(device)` (src/moe.rs:1187), summed over devices (or per device as an array) |
| `capacity` | u64 | experts | G | `fn capacity(slot_bytes)` (src/moe.rs:2271); byte form `DeviceCache.limit_bytes` (:1589) |

### 4. `prefix_tier` (the prefix store, not the session swap tier `swap.*`)

| Field | Type | Unit | Kind | Source today / hook |
|---|---|---|---|---|
| `ram_bytes`, `ram_capacity` | u64 | bytes | G | `PrefixCache` fields (src/prefix.rs:180, 176); capacity from `WW_PREFIX_RAM_MIB` |
| `disk_bytes`, `disk_capacity` | u64 | bytes | G | No running total (directory scanned only in `trim_disk_in`, src/prefix.rs:571); capacity src/prefix.rs:177 (`WW_PREFIX_DISK_MIB`) |
| `restores` | u64 | restores | C | `tier_stats::RESTORED_RAM` + `RESTORED_DISK` (src/prefix.rs:118-119), not in `/metrics` today |
| `restore_tokens` | u64 | tokens | C | Closest today: `prefix_reused_tokens` |
| `stores` | u64 | entries | C | None in general (async path only: `STORE_LANDED`, src/prefix.rs:817); hook `PrefixCache::store` (src/prefix.rs:729) |

### 5. `queue`

| Field | Type | Unit | Kind | Source today / hook |
|---|---|---|---|---|
| `depth` | u64 | requests | G | `Metrics.waiting` (src/api.rs:483), which misses jobs still in the mpsc channel (`QUEUE=8`, src/api.rs:50); include both |
| `wait_ms_p50`, `wait_ms_max` | f64 | ms | G (last N admissions) | None: `Job` has no arrival time; stamp in `post_request` (src/api.rs:363), measure in `admit()` (src/api/scheduler.rs:167) |

### 6. `gpu[]` (optional; nvidia-smi covers it)

| Field | Type | Unit | Kind | Source today / hook |
|---|---|---|---|---|
| `index`, `uuid` | u64, string | | | Engine-visible ordinal and UUID |
| `mem_used`, `mem_total` | u64 | bytes | G | `cudaMemGetInfo` in `runtime::sample_physical_free` (src/runtime.rs:1006) keeps only free; sample both from `fn metrics` |

### 7. `errors`

| Field | Type | Unit | Kind | Source today / hook |
|---|---|---|---|---|
| `http_4xx`, `http_5xx` | u64 | responses | C | `request_errors::Stats` counts by class (src/api/request_errors.rs:79-82); the status mapping is `Wire::logged_error` (src/api.rs:113) |
| `oom_retries` | u64 | retries | C | `scratch_recoveries` (src/scratch_recovery.rs:24), already in `/metrics` |
| `context_length_exceeded` | u64 | requests | C | `ContextOverflow` (src/api.rs:58) is counted as `bad_request`; hook `Wire::bad_request` (src/api.rs:124) |

### 8. Identity

| Field | Type | Unit | Kind | Source today / hook |
|---|---|---|---|---|
| `uptime_s` | f64 | s | G | None; store an `Instant` in `api::serve` (src/api.rs ~746) |
| `boot_time_s` | f64 | s | | Checkpoint open to serving; local `t` in src/main.rs:166 (only logged), pass it to `api::serve` |
| `image.label`, `image.revision` | string | | | None; `build.rs` sets no `rustc-env`; add `cargo:rustc-env=WW_GIT_SHA` and an optional runtime `WW_IMAGE` label |

## Snapshot document (`--json`, `s`)

| Key | Content |
|---|---|
| `base`, `key_mode`, `unix_ms`, `status`, `engine`, `model`, `interval_s` | Connection and identity |
| `derived` | Every series of "Derived series" (`null` when not available) |
| `gpus` | Array of GPU objects, `{"error": ...}`, or `null` with `--no-gpu` |
| `counters` | `[{path, value, per_s, avg_per_s}]` |
| `runtime_flags` | The flag snapshot or `null` |
| `metrics` | The raw `/metrics` document |

## Capture against the live engine

`ww-top --screen 150x50 --interval 6` on 2026-12-09 against the r82 production engine (idle, one 37-token chat
request sent during the interval; GPU 1/2 hold the resident weights and KV pool):

```
┌ ww-top ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│ White Whale  model DeepSeek V4.1 Flash  watched 0m06s  CONNECTED                                                                                   │
│ http://127.0.0.1:8001  key: LITELLM_MASTER_KEY from /home/theo/llm/models/.env  every 6.0s   in flight 0  waiting 0  req/s 0.16  steps/s 1.81      │
└────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
┌ capacity ────────────────────────────────────────────────────────┐┌ GPUs ──────────────────────────────────────────────────────────────────────────┐
│resident           0/6         ───────────────────────────────────││GPU1 RTX PRO 6000 Blackwell  util   0%  75/600 W  SM 2610 MHz  28C              │
│live               0/32        ───────────────────────────────────││  VRAM      94.0 GiB/95.6 GiB  ─────────────────────────────────────────────────│
│swapped            0/32        ───────────────────────────────────││GPU2 RTX PRO 6000 Blackwell  util   0%  88/600 W  SM 2610 MHz  27C              │
│swap RAM         0 B/48.0 GiB  ───────────────────────────────────││  VRAM      94.0 GiB/95.6 GiB  ─────────────────────────────────────────────────│
│swap disk        0 B/128.0 GiB ───────────────────────────────────││                                                                                │
│arena v2   254.5 MiB/256.0 MiB ───────────────────────────────────││                                                                                │
└──────────────────────────────────────────────────────────────────┘└────────────────────────────────────────────────────────────────────────────────┘
┌ decode tok/s n/a ──────────────────┐┌ prompt tok/s n/a ─────────────────┐┌ context tok/s (est.) 0 (max 0) ────┐┌ prefix reuse tok/s 0 (max 0) ─────┐
│not in /metrics                     ││not in /metrics                    ││                                    ││                                   │
│                                    ││                                   ││                                    ││                                   │
│                                    ││                                   ││                                    ││                                   │
└────────────────────────────────────┘└───────────────────────────────────┘└────────────────────────────────────┘└───────────────────────────────────┘
┌ in flight 0 (max 0) ───────────────┐┌ steps/s 1.81 (max 1.81) ──────────┐┌ step ms n/a ───────────────────────┐┌ TTFT n/a ─────────────────────────┐
│                                    ││█                                  ││not in /metrics                     ││not in /metrics                    │
│                                    ││█                                  ││                                    ││                                   │
│                                    ││█                                  ││                                    ││                                   │
└────────────────────────────────────┘└───────────────────────────────────┘└────────────────────────────────────┘└───────────────────────────────────┘
┌ counters 1-24 of 223 (j/k) ────────────────────────────────────────────────────────────────────┐┌ runtime flags gen 0 (26 switchable) ─────────────┐
│field                                                         value        /s         avg/s     ││WW_FAST_ATTN_V2=1                                 │
│max_seqs                                                      6            0          0         ││WW_FAST_ATTN_V3=1                                 │
│max_live_seqs                                                 32           0          0         ││WW_FAST_ATTN_V3_MIN_ROWS=16                       │
│swap_quantum_steps                                            32           0          0         ││WW_EXPAND_PREPARE_V2=1                            │
│requests_started                                              15           0.16       0.16      ││WW_STABLE_DOT_WS=1                                │
│prefix_reused_tokens                                          153.6k       0          0         ││WW_STABLE_DOT_WS_R=8                              │
│idle_tool_prefill_tokens                                      0            0          0         ││WW_STABLE_DOT_WS_TB=4                             │
│logical_active                                                0            0          0         ││WW_ROUTE_TOPK_V2=1                                │
│peak_logical_active                                           6            0          0         ││WW_EXPERT_EPILOGUE_FUSE=(unset)                   │
│resident                                                      0            0          0         ││WW_DRAFT_EXPERT_GROUP=(unset)                     │
│waiting                                                       0            0          0         ││WW_DECODE_INDEX_MMA=3                             │
│swapped                                                       0            0          0         ││WW_INDEX_SCORE_EPILOGUE=2                         │
│peak_swapped                                                  0            0          0         ││WW_INDEX_SELECT_BATCH=1                           │
│rotations                                                     0            0          0         ││WW_INDEX_SELECT_RADIX=1                           │
│resumes                                                       0            0          0         ││WW_INDEX_SELECT_BATCH_MIB=(unset)                 │
│suspend_failures                                              0            0          0         ││WW_QKV_PREP_FUSE=1                                │
│resume_failures                                               0            0          0         ││WW_EXPERT_GRID_FIT=1                              │
│swap.ram_limit_bytes                                          48.0 GiB     0          0         ││WW_DENSE_GROUPED=(unset)                          │
│swap.disk_limit_bytes                                         128.0 GiB    0          0         ││WW_HEAD_TOKEN_TILES=8                             │
│swap.ram_bytes                                                0 B          0          0         ││WW_HEAD_ROW_TILES=1                               │
│swap.disk_bytes                                               0 B          0          0         ││WW_VERIFY_MX_TILES=4                              │
│swap.peak_ram_bytes                                           0 B          0          0         ││WW_VERIFY_MX_TILES_UPTO=48                        │
│swap.peak_disk_bytes                                          0 B          0          0         ││WW_SPLIT_ARGMAX=1                                 │
│swap.ram_writes                                               0            0          0         ││WW_CONFIDENCE_THRESHOLD=0.4                       │
│swap.disk_writes                                              0            0          0         ││WW_CONFIDENCE_BATCH_DELTA=0.1                     │
└────────────────────────────────────────────────────────────────────────────────────────────────┘└──────────────────────────────────────────────────┘
 q quit  p pause  +/- interval  j/k scroll  g GPUs  r reset rates  s snapshot
```

## Tests

| Test | What it checks |
|---|---|
| `metrics::tests` | Rates, counter resets clamped to 0, ratios, derived series from two samples, flattening, the proposed-schema fixture (fallbacks, histogram deltas), the engine-serializer fixture (`metrics-engine.json`: rates from the new totals, rows, histogram, unix ms) and the live fixture |
| `gpu::tests` | The `nvidia-smi` CSV parser with `[N/A]` / `[Not Supported]` fields and a comma in the name; the `PATH` lookup behind the `--no-gpu` fallback |
| `config::tests` | Base, key and GPU resolution order (including the in-container port and GPU defaults), the legacy prefix fallbacks, env-file order, the `serve --port` parser |
| `tests/stub.rs` | `--json` and `--screen` against an in-process HTTP stub serving `tests/fixtures/metrics-sample.json` (recorded from the live engine) , `metrics-proposed.json` and `metrics-engine.json` (the engine's serializer: request rows, histogram, image label); 401 and connection-refused handling; the key never appears in the output; the no-terminal fallback to one frame |
| `tests/engine_top.rs` (root crate) | `white-whale top --json` and `--screen 120x40` against a stub with the key in `LITELLM_MASTER_KEY` (as in the container); the no-terminal fallback; `white-whale white-whale top` (image entrypoint) and global flags before `top`; help and errors under the `white-whale top` name; the engine's `--help` lists every subcommand. `cli_tests` in `src/main.rs` check the engine's clap arguments and the own-name stripping |
