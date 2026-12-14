<!-- status: record
conclusion: Read-only review of build, configuration, operations, tests and dependencies on main adeeecf6 (CPU only, no cargo build). 15 findings: 4 High, 10 Medium, 1 Low. High: (H1) a panicked inference worker leaves /health at 200, so the Docker healthcheck and restart: always never recover it; (H2) seven harness drivers stop production through server_up and never call restore_at_exit; (H3) garbage WW_* values boot silently (19 numeric parses fall back to defaults, the strict runtime validators never see boot values, native bools disagree on "false"); (H4) a client stop sequence that matches inside a DSML tool call fails the whole request with 500, and no test covers stops. Python suite 380 tests OK (5 skipped). cargo audit / cargo deny are not installed; dependency review by cargo tree only.
-->
# Code review: build, configuration and operations (2026-12-13)

Read-only review of the engine's build, configuration, operations, tests and dependencies. It is for whoever fixes
the findings and for reviewers of later operational changes. Nothing was changed.

| Item | Value |
|---|---|
| Revision | `origin/main` `adeeecf6` |
| Scope | `build.rs`, `Cargo.toml`/`Cargo.lock`, `deploy/`, `compose.yml`, `tools/`, `src/env*.rs`, `src/runtime_flags.rs`, boot and shutdown (`src/main.rs`, `src/api.rs`, `src/prefix.rs`), tests, CI, the harness's restore path |
| Method | Reading, `rg`, the CPU checks below. No `cargo build` or `cargo test`: a GPU session holds the host lock |
| Evidence labels | **verified**: confirmed by reading the code; **suspected**: inferred, not reproduced |

## 1. Commands run

| Command | Result |
|---|---|
| `python3 -m unittest discover -s tests -p 'test_*.py'` | `Ran 380 tests in 59.155s`, `OK (skipped=5)`. The skips need the pack tokenizer, session raw data, the OpenAI/Anthropic SDKs, or a clean `deploy/.env` |
| `cargo tree --offline --locked -d -e normal` | Duplicate versions: `base64` 0.13/0.23, `cpufeatures` 0.2/0.3, `darling` 0.20/0.24, `getrandom` 0.2/0.3/0.4, `rand` 0.8/0.9, `syn` 2/3. All are transitive |
| `cargo tree --offline -i paste` / `-i onig_sys` / `-i esaxx-rs` | All three come in through `tokenizers` 0.22.2 default features. `paste` 1.0.15 is unmaintained (RUSTSEC-2024-0436, informational) |
| `cargo audit`, `cargo deny` | Not installed. No advisory database is on the host, so advisories and yanked versions were **not checked** |
| `grep 'source = "git' Cargo.lock` | No git dependencies; all 230 packages come from crates.io |
| Scripts that compare env reads in `src/`, `native/` and `build.rs` with `tools/configuration.toml` | 423 `WW_*` names in code; 389 `[flags]` entries. The only undocumented names are test fixtures. 25 sampled toml defaults match the code |
| 10 API.md endpoints and 20+ CONFIGURATION.md flags checked against the router and readers | Paths, methods, auth and error shapes match. The mismatches are M12 and L15 |

## 2. Summary

| Id | Severity | Finding | File:line | Trigger |
|---|---|---|---|---|
| H1 | High | `/health` is a constant 200: a dead inference worker leaves a "healthy" container that answers 500 to every request, and `restart: always` never fires | `src/api.rs:1381`, `:777-783`, `:1497-1500` | Any panic in the `inference` thread |
| H2 | High | Seven harness drivers stop production (`server_up` → `stop_production`) and never call `restore_at_exit` | `benchmarks/harness/lib.sh:178-182`; `decode.sh:11`, `quality.sh:12`, `mixed.sh:9`, `long_ctx.sh:13`, `prompts.sh:9`, `agent_tail.sh:9`, `repro196.sh:9` | Running a driver on its own, as the harness README documents |
| H3 | High | Garbage values boot silently: numeric parses fall back to defaults, boot values skip the strict validators, and native bools disagree on `false` | `src/moe.rs:691-694`, `src/runtime_flags.rs:197`, `native/dense.cu:785` | `WW_MOE_HEADROOM_MIB=4G`, `WW_PINNED_H2D=false`, `WW_X=true` |
| H4 | High | A client stop sequence that matches inside a DSML tool call fails the request (500 or a stream `api_error`). No test covers stops on any wire | `src/chat.rs:1029-1047`, `src/api.rs:1950-1953` | `stop: ["\n"]` (or any stop that appears in tool arguments) with tools |
| M5 | Medium | Misspelt `WW_*` names are ignored without a warning; `is_known` is used only in tests | `src/env_registry.rs:121`, `src/env.rs:127` | `WW_DECODE_FUZE=hop` in `models/.env` |
| M6 | Medium | Base `compose.yml` enables `WW_TP2_ASYNC_PEER=1`, the setting that produced Xid 31 in 2 of 2 concurrent-400k runs | `compose.yml:65`; `docs/engine.md:90` | `ww up --profile base` or `docker compose -f compose.yml up` |
| M7 | Medium | The port is bound only after model load and warm-up; a busy port costs a full load, then a crash loop under `restart: always` | `src/api.rs:1426` vs `:1484` | Port 8001 held by a leftover bench container or vLLM |
| M8 | Medium | Shutdown drain has no deadline; past the 4 min grace, SIGKILL cuts persists, and orphan `.tmp*` files are never cleaned | `src/api.rs:1491-1493`, `src/prefix.rs:2236`, `:1482-1493` | `ww down` with six long streams |
| M9 | Medium | An unusable prefix directory silently disables the disk tier. The container defaults to UID 1000, while `ww up` creates the directory 0700 for the invoking user | `src/prefix.rs:750-760`, `compose.yml:12`, `tools/ww:198` | Operator UID ≠ 1000; root-owned tier; ENOSPC |
| M10 | Medium | `deploy/build-image.sh` (no tag argument) retags the image named by `WW_TP2_IMAGE` in `deploy/.env`, which is the production selection that `ww switch-image` and `ww rollback` write | `deploy/build-image.sh:34`, `:43` | A build after `ww switch-image` or `ww rollback` |
| M11 | Medium (suspected) | The prefix-tier namespace hashes flags and checkpoint files but not the engine build; old snapshots restore after an image roll unless wiped by hand | `src/prefix.rs:170-241` | An image roll that changes prefill numerics without a namespaced flag |
| M12 | Medium | The Responses wire drops `seed`, `stop`, `n`, `chat_template_kwargs` and top-level `reasoning_effort`; API.md lists them as honoured on all wires | `src/chat.rs:595-599`; `API.md:282-298` | A Responses client sending `seed` or `stop` |
| M13 | Medium | No test CI. Releases publish without tests, actions are pinned by tag, and the pack-dependent goldens pass green without the pack | `.github/workflows/release-image.yml:43-187`, `src/chat.rs:1514-1527`, `src/tokenizer_mode.rs:181` | Any push, or a release tag |
| M14 | Medium | `crate::env::var` runs on every decode layer and draft step: two `getenv` calls plus a `format!` per read | `src/batch.rs:1035`, `:1048`, `:1051-1053`; `src/draft.rs:248`, `:255`; `src/env.rs:29` | Every decode step (production has `WW_DECODE_GRAPH` unset) |
| L15 | Low | The default deployment is an open server on `0.0.0.0` with host networking (a warning only), and the `WW_ADMIN_FLAGS` default is documented two ways | `compose.yml:19`, `:161`; `src/api.rs:1413-1417`; `src/runtime_flags.rs:24`, `:412` vs `:433-438` | No key in `deploy/.env` |

## 3. High findings

### H1. A dead inference worker reports healthy

- **Evidence (verified):**
  - `.route("/health", get(|| async { StatusCode::OK }))` (`src/api.rs:1381`). The `/metrics` `health` block is a default `{status: 200, ok: true}` that is never written (`src/api/live.rs:483-491`).
  - When the job channel is closed, each request gets 500 `"inference worker is unavailable"` (`src/api.rs:777-783`).
  - The worker's panic is observed only at `worker.join()`, after axum returns (`src/api.rs:1497-1500`). `Cargo.toml` does not set `panic = "abort"`.
- **Failing scenario:** an `unwrap` or `expect` panics on the inference thread. The HTTP server keeps running and the compose healthcheck (`compose.yml`, `/health` must contain ` 200 `) stays green. `restart: always` never fires, and every client gets 500 until a person notices. A poisoned `metrics` mutex (`lock().unwrap()`, `src/api.rs:794`, `:1194`) makes admission panic as well (suspected).
- **Bounded fix:**
  - A drop guard in the worker thread sets a global `ENGINE_DEAD` flag.
  - `/health` then answers 503 and `metrics.health` reports `ok: false`.
  - Optionally the process exits after a short grace so Docker restarts it.
- **Test to add:** a router test with a `BatchEngine` that panics on its first job (`schedule_with_flags` already takes a generic engine). Send one request, then assert `/health` is 503 and `metrics.health.ok == false`.

### H2. Harness drivers stop production without restoring it

- **Evidence (verified):**
  - `server_up` calls `stop_production` (`benchmarks/harness/lib.sh:178-182`).
  - None of these drivers calls `restore_at_exit` or `restore_production`, and none sets a trap: `decode.sh`,
    `quality.sh`, `mixed.sh`, `long_ctx.sh`, `prompts.sh`, `agent_tail.sh`, `repro196.sh`.
  - `lib.sh` installs no trap of its own. The drivers that do restore: `warm_bracket.sh`, `gate.sh`, `turn_ttft.sh`,
    `perf_capture.sh`, `verify_rows.sh`, `prefix_share.sh`, `profile.sh`, `prefix_grid.sh`, `vllm_reference.sh`
    (`restore_at_exit`); `confidence_trace_boot.sh:72` and `clear_mode3_hang.sh` (`restore_production` in a trap).
  - The tests cover the rule only through `warm_bracket.sh` (`tests/test_warm_bracket.py:676-720`).
- **Failing scenario:** `benchmarks/harness/decode.sh probe WW_X=1` run on its own, as the harness README's driver table allows. Production stops, and the driver ends (or `server_up` fails and the driver runs `exit 1`) with production down. This is the session T failure (production down for 2 h 10 min) through another entry point, and it breaks the AGENTS.md rule "Every harness run restores production at its end".
- **Bounded fix:** in `lib.sh`, install a default `EXIT` trap the first time `server_up` runs: `server_down` (unless `KEEP`), then `restore_at_exit`, then `production_postcheck`. Drivers that set their own trap chain to it. The fix is in one file.
- **Test to add:** extend the `test_warm_bracket.py` mock harness so it runs each `server_up` driver with a failing compose stub. Assert that `restore.log` records the restore decision and the last stdout line is `production: up`.

### H3. Garbage configuration values boot silently

- **Evidence (verified):**
  - 19 numeric reads use `.parse().ok()` with a default. An example, `src/moe.rs:691-694`:

    ```rust
    crate::env::var("WW_MOE_HEADROOM_MIB").ok().and_then(|v| v.parse::<usize>().ok()).map_or(512 << 20, |mib| mib << 20)
    ```

    Others: `WW_COLD_RING` (`src/moe.rs:3596`), `WW_PEER_PAGES_MIB` (`src/attention.rs:1211`), `WW_RECLAIM_MIN_MIB` (`src/runtime.rs:1480`), `WW_TP2_GROUP_ROWS` (`src/moe/tp2.rs:13`); native `atoi` for `WW_WOB_SLICES`, `WW_COLLECT_SLICES`, `WW_FREE_BATCH_SPIN_US`.
  - The 98 runtime-switchable flags have strict validators. They run only on `POST /admin/flags` (`src/runtime_flags.rs:277`); `boot()` stores the raw env text (`src/runtime_flags.rs:197`), so `GET /admin/flags` can report `"true"` while the reader runs as off.
  - The bool readers use three different rules:

    | Rule | Example | `false` means | `10` means |
    |---|---|---|---|
    | Exact `"1"` (117 Rust reads) | `src/batch.rs:1035` | off | off |
    | `v[0] != '0'` (default-on) | `native/dense.cu:785`, `native/moe.cu:1185`, `src/attention.rs:2873` | **on** | on |
    | `v[0] == '1'` (about 12 native reads) | `native/dense.cu:964` | off | **on** |

- **Failing scenario:** `WW_MOE_HEADROOM_MIB=4G` boots with 512 MiB of headroom instead of 4096 MiB, a VRAM OOM / Xid risk. `WW_PINNED_H2D=false` keeps pinned H2D on. A benchmark arm with a mistyped value measures the default and reports it as the arm.
- **The WW_DEBUG_SYNC class is clean:** 13 presence-only checks remain (`src/decode_arena.rs:105`, `src/prefix_restore.rs:484`, `:557`, `src/own_output.rs:1328-1329`, `src/prefix_direct.rs:169`, `src/model.rs:2378`, `src/batch.rs:1276`, `:1373`). All gate `/metrics` blocks or tests, not engine behaviour.
- **Bounded fix:**
  - At serve boot, run each `runtime_flags::FLAGS` entry's `valid` on its non-empty boot value and fail the boot on an error.
  - Replace the 19 fallbacks with one `env::parse_or(name, default, range) -> Result` that rejects non-empty garbage.
  - Add one `parse_bool01` in `src/env.rs` and one in a native header, both refusing anything but `0`/`1`/empty.
- **Test to add:**
  - A table test: every switchable flag refuses `"garbage"` at boot and accepts each value in `accepts`.
  - A source lint in `src/env_registry/tests.rs` that refuses `.parse().ok()` after a `WW_` read, `.is_some()` on a `WW_` read, and native `v[0] ==` / `!=` comparisons.
- **Status (2026-12-13): fixed** on branch `fix/env-parsing` (not merged). A bad value now fails the boot with one line per
  setting, `WW_X="<value>" is invalid: accepted <form> or "" (unset)`; unset and empty still mean the default.
  - **Boot check:** `env_registry::check_boot` runs in `src/main.rs` before the model opens, after the CLI exports
    (`--drafter`, `--spec-k`). It validates every set `WW_*` value against, in order:
    - the runtime flag's own `valid` (the `/admin/flags` validator; part b);
    - the integer table `env::INTS` (33 names, range and unit);
    - the 0/1 switches `env_registry::BOOL01` (the 217 `kind = "bool"` flags of the toml);
    - the native table (`ds_env_native_check`, part c).
  - **Typed getters:** `env::int_or` / `env::int_opt` (ASCII digits in range, no unit suffix: `4G` is refused) and
    `env::bool01_or`. 29 Rust read sites migrated: 22 engine sites of 23 names (`attention_cp_index` `env_usize`
    serves the three `WW_CP_INDEX_*` integers; the list includes `WW_ENGRAM_RETURN_SLICES` and
    `WW_PREFILL_COPY_HIDE_SLICES`, whose parsers also fell back) and 7 GPU-test sites. `WW_PROMPT_INDEX_V2_MIB` keeps
    its clamping reader and is validated at boot only. Out-of-range values that used to fall back (`WW_OWNER_DIV=32`)
    fail.
  - **Native:** one parser set in `native/env_flag.cuh` (`ww_env_bool01`, `ww_env_int`, `ww_env_choice`); a value
    outside the form stops the process with the same message. `native/env_check.cu` lists every native read; the Rust
    boot check calls it, and the registry tests keep it equal to the read sites, `BOOL01` and `INTS`, with parser parity
    on 16 probe values.
  - **Tests:** `garbage_values_fail_the_boot` (the scenarios above), `switchable_flags_use_their_strict_validator_at_boot`
    (all 98 refuse `garbage` with the 400 text; listed words and range ends accepted), `reads_are_strict` (the source
    lint: no `.parse().ok()` default after a `WW_` read, no raw native read, no `atoi`),
    `native_table_mirrors_the_registry`, `bool01_and_ints_match_the_configuration_kinds`,
    `deploy_values_pass_the_boot_check` (compose.yml, every profile, override.yml, production.env), and in `src/env.rs`
    `integers_are_strict`, `switches_accept_only_zero_and_one`, `getters_never_fall_back_on_garbage`.
    The `.is_some()` presence checks stay: all gate `/metrics` blocks or tests (the "clean" list above).

Native environment reads, before and after: 37 reads in `native/` (33 converted, of 32 names; 4 unchanged) and 4 in
test programs. A value outside the "After" form now fails the boot.

| Variable | Site | Before | After |
|---|---|---|---|
| `WW_PINNED_H2D` | `native/dense.cu` | on unless `v[0] == '0'`: `false` read as on | `ww_env_bool01(.., true)` |
| `WW_RECIPE_ASYNC_META` | `native/recipe_prefill.cu`, `tests/moe_pressure.cu` | on unless `v[0] == '0'` | `ww_env_bool01(.., true)` |
| `WW_DECODE_GRAPH_STRICT` | `native/decode_graph.cu` | on unless `v[0] == '0'` | `ww_env_bool01(.., true)` |
| `WW_SLOT_POOL_INTERNAL_DEPS` | `native/moe.cu` | on unless `v[0] == '0'` | `ww_env_bool01(.., true)` |
| `WW_MOE_INLINE_WIDE` | `native/moe.cu` | on unless `v[0] == '0'` | `ww_env_bool01(.., true)` |
| `WW_XFER_COLLECT` | `native/moe.cu` | on unless `v[0] == '0'` | `ww_env_bool01(.., true)` |
| `WW_FREE_ALL_DEVICES` | `native/dense.cu`, `native/pool_lifetime.cuh`, `tests/pooled_lifetime.cu` | `v[0] == '1'`: `10` read as on | `ww_env_bool01(.., false)` |
| `WW_RELEASE_TRACE` | `native/release_trace.cuh` | `v[0] == '1'` | `ww_env_bool01(.., false)` |
| `WW_HALVES_CONCURRENT` | `native/parallel_dense.cu` | `v[0] == '1'` | `ww_env_bool01(.., false)` |
| `WW_FUSED_GEMV`, `WW_STABLE_DOT_WS`, `WW_DOT_TILE` | `native/dense.cu` | `v[0] == '1'` | `ww_env_bool01(.., false)` |
| `WW_SLOT_ASYNC_ALLOC` | `native/moe.cu`, `tests/pooled_lifetime.cu` | `v[0] == '1'` | `ww_env_bool01(.., false)` |
| `WW_SLOT_FREE_ALL`, `WW_FAST_BUILD`, `WW_ROUTE_TOPK_V2`, `WW_HALF_COLLECT`, `WW_STAGE_STREAM` | `native/moe.cu` | `v[0] == '1'` | `ww_env_bool01(.., false)` |
| `WW_ASYNC_TRANSIENTS` | `native/pool_lifetime.cuh`, `tests/pooled_lifetime.cu` | exactly `"1"` (test: `v[0] == '1'`) | `ww_env_bool01(.., false)` |
| `WW_BATCH_TOPK`, `WW_PREFILL_SAMPLED_TOPK` | `native/attention_index.cuh` | exactly `"1"` | `ww_env_bool01(.., false)` |
| `WW_PREFILL_LT`, `WW_PREFILL_BLAS` | `native/dense.cu` | exactly `"1"` | `ww_env_bool01(.., false)` |
| `WW_EXPERT_EPILOGUE_FUSE`, `WW_DRAFT_EXPERT_GROUP`, `WW_EXPERT_FLAT`, `WW_MOE_CUDA_GRAPH_TRACE` | `native/moe.cu` | exactly `"1"` | `ww_env_bool01(.., false)` |
| `WW_WOB_SLICES` | `native/parallel_dense.cu` | `atoi`, clamped to 1..8: `4x` read as 4 | `ww_env_int(.., 1, 1, 8)`, outside → refused |
| `WW_COLLECT_SLICES` | `native/moe.cu` | `atoi`, clamped to 1..8 | `ww_env_int(.., 1, 1, 8)` |
| `WW_FREE_BATCH_SPIN_US` | `native/dense.cu` | `atoi`, negative = 0 | `ww_env_int(.., 15, 0, 2^31-1)` |
| `WW_HOP_FUSION_TP_RETURN` | `native/parallel_dense.cu` | exactly `"direct"`, anything else push, unvalidated | `ww_env_choice("push,direct")` |
| `WW_POOL_SLACK_FREE` | `native/moe.cu` | `"0"` off, `1…` on, anything else automatic | `ww_env_choice("0,1")` → `pool_slack_choice` |
| `WW_EXPAND_PREPARE_V2`, `WW_FAST_ATTN_V2`, `WW_FAST_ATTN_V3` | `native/residual.cu`, `native/attention.cu` | exactly `"1"` (parser shared with the runtime flag's `encode`) | unchanged; validated at boot by the runtime flag validator |
| `WW_FAST_ATTN_V3_MIN_ROWS` | `native/attention.cu` | digits up to 4096, else 0 (shared parser) | unchanged; validated at boot (`0..=4096`) |

### H4. A stop sequence inside a tool call fails the request

- **Evidence (verified):**
  - `Parser::push` matches client stops in every phase, including `Phase::Tools` and `Phase::Reason` (`src/chat.rs:1029-1047`). A stop found before the `CALLS_END` control ends the parse inside the DSML body.
  - `Active::consume` then runs `ensure!(!self.parser.incomplete_call() || length, "model produced an unterminated DSML call")` (`src/api.rs:1950-1953`). The request fails with 500, or with a stream `api_error` after partial output.
  - Malformed DSML from the model (`parse_calls`, `src/chat.rs:968-1011`) also fails the whole response instead of falling back to text.
  - No test asserts `stop_sequence` / `finish_reason: "stop"` on any wire. Stops are not part of the GPU identity gates.
- **Failing scenario:** an agent sends `stop: ["\n\n"]` (or `"</"` and similar) together with tools. The first tool call whose arguments contain the stop string fails the turn. That is a correctness fault on the coding-agent workload, invisible to every greedy identity gate.
- **Bounded fix:** apply client stops only in `Phase::Text`, or at least not in `Phase::Tools`. Document the choice for `Phase::Reason` in API.md (vLLM applies stops to the whole output).
- **Test to add:** mock-engine conformance tests on all three wires: a stop in the reasoning, in the answer text and in a tool argument; malformed DSML. Assert the stop reason and that the tool call survives.

## 4. Medium findings

### M5. Misspelt names are ignored

- **Evidence (verified):** `env_registry::is_known` (`src/env_registry.rs:121`) is called only from `src/env_registry/tests.rs:203`, `:209`. `normalize_process_env` (`src/env.rs:127`) scans `DS4_*` names only.
- **Failing scenario:** `WW_DECODE_FUZE=hop` in `models/.env` boots on the default without a log line.
- **Bounded fix:** after `normalize_process_env`, warn once for each `WW_*` name that `is_known` rejects. Fail the boot when `WW_STRICT_ENV=1`, and set that in the harness.
- **Test to add:** a pure `unknown_names(iter)` helper test: a typo is reported; FLAGS, UNREAD and setup names are not.
- **Status (2026-12-13): fixed in the engine** on branch `fix/env-parsing` (not merged).
  - The boot check (H3) logs one line listing every unknown `WW_*` name in the engine's environment:
    `env: warning: unknown WW_* names, ignored (a typo? WW_STRICT_ENV=1 makes this fatal): WW_DECODE_FUZE`.
  - `WW_STRICT_ENV=1` (new boot-only 0/1 flag) makes it a boot error.
  - Known = `FLAGS`, `UNREAD` and `env_registry::EXTERNAL`: the `[setup]` names only Compose and the tools read, and
    the harness and tool names (`WW_BENCH_*`, `WW_MOCK_*`, `WW_BASE`, `WW_IMAGE`, ...).
  - The legacy prefix keeps working: `normalize_process_env` maps it first, so a legacy-prefix typo is reported under
    its `WW_` name.
  - Tests: `unknown_names_are_reported` (typo found; every registered, unread, setup and harness name accepted; strict
    mode; a scan of `benchmarks/harness/` and `tools/` for names missing from `EXTERNAL`).
- **Correction (2026-12-13):** the failing scenario does not reach the engine. Compose passes only the names its files
  list, so a typo in `models/.env` (or an unknown `ENV=VAL` harness argument) never enters the container. The engine
  check covers `docker run -e`, direct runs and compose file entries. `WW_STRICT_ENV=1` was therefore not added to the
  harness: it would catch nothing the harness can produce. Open: a host-side check of env-file names against
  `tools/configuration.toml` in `tools/ww` and the harness `apply_env`.
- **Review (2026-12-13):** correction confirmed (no `env_file:` in any service; `--env-file` only feeds interpolation).
  The host-side check is specified as follow-up F1 in the
  [env-parsing review](env-parsing-2026-12-13-review.md#5-m5-the-host-side-gap-follow-up-f1).

### M6. Base compose enables the Xid 31 setting

- **Evidence (verified):** `compose.yml:65` has `WW_TP2_ASYNC_PEER: ${WW_TP2_ASYNC_PEER:-1}`; the production profile has `:-0` (`deploy/profiles/tp2-prefill.yml:63`). `docs/engine.md:90` records Xid 31 in 2 of 2 concurrent-400k runs with it on and 0 of 5 with it off.
- **Failing scenario:** `ww up --profile base` (documented in `docs/operate.md:11`) or a plain `docker compose -f compose.yml up` runs the faulting setting.
- **Bounded fix:** default `0` in `compose.yml`. Base compose should never be less safe than the engine default (unset = off).
- **Test to add:** a `tests/test_configuration.py` case that every bool whose toml `default` is off and whose production value is `0` is not `1` in base `compose.yml`, unless the toml carries an explicit exemption.

### M7. The port is bound after warm-up

- **Evidence (verified):** `model.warm_up(limits.resident)?` (`src/api.rs:1426`) runs before `TcpListener::bind(addr)` (`src/api.rs:1484`). A bind error exits non-zero.
- **Failing scenario:** port 8001 is held by a leftover `white-whale-bench` or a vLLM container. The engine loads for minutes, then exits 1. `restart: always` turns that into a loop of full model loads, each pinning about 70 GB of host RAM.
- **Bounded fix:** bind a `std::net::TcpListener` right after `ApiConfig::from_env`, set it non-blocking, and convert it with `tokio::net::TcpListener::from_std` at serve time.
- **Test to add:** with `127.0.0.1:<port>` held, the bind step fails before `Model::open`.

### M8. Unbounded drain and orphan temp files

- **Evidence:**
  - Verified: `with_graceful_shutdown` waits for one SIGTERM/SIGINT and then for every stream to finish (`src/api.rs:1491-1493`). Nothing cancels or caps streams.
  - Verified: the worker drains and `PrefixCache::drop` joins the persist threads (`src/scheduler.rs:835-839`, `src/prefix.rs:655-662`).
  - Verified: tier writes go through `NamedTempFile::new_in(dir)` and `persist` (`src/prefix.rs:2236-2241`). A torn `.kv` file is rejected on load by size, magic, key and checksum (`src/prefix.rs:1587-1601`).
  - Verified: `trim_disk_in` skips every name that is not `<64 hex>.kv` (`src/prefix.rs:1482-1493`), so `.tmp*` files are never counted or evicted.
  - Suspected: six streams allowed up to 65,536 tokens each can outlast `stop_grace_period: 4m` (`compose.yml:7`) and `ww down --timeout 240`.
- **Failing scenario:** SIGKILL lands mid-persist. Clients get truncated streams, and each unclean stop leaves a multi-GB `.tmp*` file that `WW_PREFIX_DISK_MIB` never accounts for, until `/home` fills.
- **Bounded fix:**
  - On SIGTERM, stop admissions. After `WW_SHUTDOWN_DRAIN_S` (below the grace period), finish active slots with an error event so the worker exits and persists are joined. Exit at once on a second signal.
  - At boot, under the directory lock, delete `.tmp*` files in the tier.
- **Test to add:** create `dir/.tmpXYZ`, call `PrefixCache::new`, assert the file is gone. Add a scheduler test with a never-ending fake engine that asserts the worker returns within the drain deadline.

### M9. An unusable tier directory disables the disk tier silently

- **Evidence (verified):**
  - `src/prefix.rs:750-760` handles a failed `DirBuilder::create` with `eprintln!("KV disk directory unavailable: {e}"); dir = None;`. A failed store opener logs and sets `out.dir = None`. ENOSPC mid-run is only logged (`src/prefix.rs:2246`).
  - The container runs as `${WW_RUN_UID:-1000}:${WW_RUN_GID:-1000}` (`compose.yml:12`; `tools/ww:59`).
  - `ww up` creates a missing tier with `prefix.mkdir(mode=0o700)`, owned by the invoking user (`tools/ww:198`). The harness sets `WW_RUN_UID=$(id -u)` (`benchmarks/harness/lib.sh` `apply_env`), but `ww` does not.
- **Failing scenario:** an operator whose UID is not 1000 runs `ww up` on a new host. The engine serves with no disk tier, so every restart re-prefills about 400k-token contexts cold. The only signs are one boot line and `prefix_tier.disk_capacity: 0`. The same happens after the stage-3 `mv` of the tier with the wrong owner.
- **Bounded fix:**
  - When `WW_PREFIX_DIR` and `WW_PREFIX_DISK_MIB > 0` are both set, fail the boot (or add `WW_PREFIX_DISK_REQUIRED=1`, on in compose).
  - Default `WW_RUN_UID`/`WW_RUN_GID` in `ww` to the caller's IDs.
  - Count store failures in `/metrics`.
- **Test to add:** `PrefixCache::new` on a mode-0500 temp directory with the requirement on returns `Err`. A `tests/test_ww.py` case asserts that `ww up` passes the caller's UID.

### M10. A default image build can retag the production selection

- **Evidence (verified):** `deploy/build-image.sh:34` imports `WW_TP2_IMAGE` from `deploy/.env`, then `tag=${2:-${WW_TP2_IMAGE:-}}` (`:43`). `ww switch-image` and `ww rollback` write exactly that line (`tools/ww` `write_image`). `docs/setup.md:39` documents the behaviour, but not its consequence.
- **Failing scenario:** after `ww switch-image white-whale:bccab1e8` (or a rollback), `deploy/build-image.sh host` from a newer checkout moves `white-whale:bccab1e8` onto the new, unqualified build. The next container recreate, the harness restore or `ww up` runs untested code under the old name. The `ww rollback` history then points at a tag that no longer means what it recorded. A dirty checkout only warns (`git diff --quiet ... || echo warning`).
- **Bounded fix:** ignore `WW_TP2_IMAGE` from `deploy/.env` in `build-image.sh`, and take only an explicit argument or exported variable. Refuse to overwrite an existing tag whose revision label differs, unless `FORCE=1`.
- **Test to add:** a `DRY_RUN=1` case in `tests/test_ww.py`: with `deploy/.env` containing `WW_TP2_IMAGE=x:y`, the printed `docker build` line tags `white-whale:<sha>`, not `x:y`.

### M11. Prefix snapshots survive an engine change (suspected)

- **Evidence:** `namespace_with` (`src/prefix.rs:170-241`) hashes the format magic, the chunk size, a hand-kept list of prompt-path flags, and the checkpoint and tokenizer files. It does not hash `WW_BUILD_REVISION` or the native objects. CONFIGURATION.md (`WW_HOST_PREFIX_DIR`) and `ww switch-image` rely on a manual wipe.
- **Failing scenario:** an image changes prefill numerics without a namespaced flag, and the operator skips the wipe. Old snapshots restore, warm and cold outputs differ, and identity gates run against production disagree with fresh boots.
- **Bounded fix:** add the build revision (or a hash of `libwhitewhale.a`) to the namespace, with an opt-out for deliberate cross-build reuse.
- **Test to add:** a unit test that a different revision gives a different namespace.

### M12. Responses wire drops documented fields

- **Evidence (verified):** `chat::responses_request` copies only `model`, `stream`, `temperature`, `thinking_temperature`, `think_style`, `max_output_tokens`, `tools` and `tool_choice`, plus `reasoning.effort` and `text.format` (`src/chat.rs:595-599`, `:610-625`). API.md "Fields common to all wires" (`API.md:282-298`) lists `seed`, `stop`, `n`, `chat_template_kwargs` and `reasoning_effort` as honoured.
- **Failing scenario:** a Responses client sends `seed: 7` and gets an unseeded run, sends `stop` and gets no stop, or sends `n: 2` and gets no 400. None of these returns an error.
- **Bounded fix:** copy the fields in `responses_request`, or mark them "ignored on Responses" in API.md. The OpenAI Responses API has no `stop`, so documenting is enough for that one.
- **Test to add:** a conformance test that a Responses request with an invalid `seed` (`-1`) gets 400, as on chat completions.

### M13. No test CI; the release path is unverified

- **Evidence (verified):**
  - `.github/workflows/release-image.yml` is the only workflow. On pull requests it runs `docker build --check` only when a Dockerfile changes. On `v*` tags it builds and pushes with `contents: write` and `packages: write`. Neither the workflow nor `deploy/Dockerfile.source` runs `cargo test` or the Python suite.
  - Third-party actions are pinned by tag, not by commit SHA (`docker/build-push-action@v6`, `docker/login-action@v3`, `docker/metadata-action@v5`, lines 43–187).
  - `deploy/Dockerfile.source` installs Rust with `curl -fsSL https://sh.rustup.rs | sh` (version pinned, installer not checksummed). The workflow installs `huggingface_hub>=0.34` unpinned.
  - `checkpoint_goldens_and_plain_control_spelling` (`src/chat.rs:1514-1527`) and `fast_and_parallel_ids_equal_hf` (`src/tokenizer_mode.rs:181`, `:243`) print "skipped" and pass when `/mnt/models/dsv41-flash-exl3/tokenizer.json` is absent. `docs/testing.md` lists the first as part of the default suite.
  - The registry consistency tests need the native features to link (`src/env_registry/tests.rs:1-3`).
  - No toolchain file pins Rust for host builds (`rust-toolchain.toml` is absent; `ww-top` uses edition 2024, which needs Rust 1.85 or later).
- **Failing scenario:** a chat-template, tokenizer or configuration regression merges and is published as a release image. Nothing fails until a GPU session or a user finds it.
- **Bounded fix:**
  - A push/PR workflow: CUDA toolkit (nvcc only, no GPU), `cargo test --release --locked`, `python3 -m unittest`, `tools/gen_configuration.py --check`.
  - Pin actions by SHA.
  - `WW_REQUIRE_PACK=1` turns the pack skips into failures, and `test_all.sh` sets it when the pack exists.
  - A `rust-toolchain.toml` with 1.100.0.
- **Test to add:** the workflow itself, plus one seeded T=1 reference digest and one Anthropic tool-call fixture in the GPU identity set (today the gates are greedy only, through chat completions).

### M14. Environment lookups on the decode hot path

- **Evidence (verified call sites; cost estimated, not measured):**
  - Inside `for layer in 0..40` (`src/batch.rs:808`):
    - `crate::env::var("WW_Y_BF16")` (`src/batch.rs:1035`);
    - `WW_ACT_TRACE` and `WW_DEBUG_SYNC` (`:1048`);
    - eager `format!` strings for `debug_sync` and `trace_act` (`:1051-1053`), although both helpers cache their switch.
  - The same pattern appears in `src/prompt_lanes_forward.rs:456`, `:466`.
  - Per draft step: `Gate::configured` reads four flags (`src/draft.rs:248`, `src/confidence.rs:81-99`); `WW_TREE_PROBE` (`src/draft.rs:255`); `WW_H_BF16` (`src/runtime.rs:2736`).
  - Each `crate::env::var` does two `getenv` calls (`WW_X`, then `DS4_X`) and a `format!` (`src/env.rs:29`), although `normalize_process_env` has already removed every `DS4_*`.
  - Estimate: about 90 lookups, 180 env-lock acquisitions and roughly 200 allocations per decode step.
- **Failing scenario:** host-side time on the critical path that the idle-ledger work tries to remove. It also contradicts the CONTRIBUTING rule that values are read once per boundary through the `Override` cell.
- **Bounded fix:**
  - Use the cached `OnceLock` switches at the per-layer sites, with lazy stage text.
  - Cache the env part of `Gate`.
  - Skip the legacy lookup in `env::var_os` once normalisation has run.
- **Test to add:** a source lint that refuses `crate::env::` reads outside `get_or_init` in `batch.rs`, `prompt_lanes_forward.rs` and `draft.rs`.
- **Status (2026-12-13): fixed** on branch `fix/env-parsing` (not merged). Every moved value is boot-only, or the boot
  side of a runtime flag whose `Override` cell is still read at the same point, and the process environment does not
  change after the boot check. The values in effect, and so the identity, are unchanged.

  | Call site | Before | After |
  |---|---|---|
  | `src/batch.rs`, `src/prompt_lanes_forward.rs` layer loops | `WW_ACT_TRACE`, `WW_DEBUG_SYNC`, `WW_Y_BF16` read per layer | `runtime::act_trace_on`, `debug_sync_on`, `y_bf16` (`OnceLock`) |
  | the same, plus two prompt sites in `src/model.rs` | 26 eager `format!` stage texts for `debug_sync` / `trace_act` | `debug_sync_with` / `trace_act_with`: text built only when the switch is on |
  | `src/confidence.rs` `Gate::configured_with` (per draft step) | `WW_CONFIDENCE_THRESHOLD`, `_BATCH_DELTA`, `_TRACE`, `WW_BATCH_DRAFT_BUDGET_PER_REQUEST`, `WW_ADAPTIVE_DRAFT_BUDGET` | `env_part()` read once; the threshold, delta and trace cells are still consulted per step |
  | `src/draft.rs` | `WW_TREE_PROBE` per draft call, `WW_ADAPTIVE_DRAFT_BUDGET_TRACE` per budget trace | `OnceLock` |
  | `src/runtime.rs` `move_activation_bf16` | `WW_H_BF16` per call | `h_bf16_env()` (`OnceLock`) |
  | `src/moe.rs` `run_group`, `routes` | `WW_ACT_TRACE` per expert group, `WW_PREFILL_ROUTER_BOUNDS` per prompt layer | `act_trace_on`, `OnceLock` |
  | `src/moe/tp2.rs` `verify_shard` | `WW_SHARD_VERIFY` re-read per verified shard | `shard_verify_budget()` (`OnceLock`) |
  | `src/env.rs` `var_os` (every remaining read) | two `getenv` and two `format!` | one `getenv` once `normalize_process_env` has run |

  Measured with [`benchmarks/micro/env-read-cost-20261213.rs`](../../benchmarks/micro/env-read-cost-20261213.rs), two
  runs on the workstation's CPU with the production environment (285 variables) loaded
  ([raw](../../benchmarks/results/agents/env-parsing-20261213/env-read-cost.txt); a GPU session was running):

  | Item | Run 1 | Run 2 |
  |---|---|---|
  | One read before (unset / set name) | 506 / 531 ns | 517 / 538 ns |
  | One read after normalisation (unset / set) | 336 / 370 ns | 311 / 357 ns |
  | `OnceLock` switch | 0.2 ns | 0.2 ns |
  | Eager stage `format!` / lazy, switch off | 24.7 / 0.5 ns | 24.9 / 0.5 ns |
  | Decode layer loop per step (80 reads, 200 strings) before → after | 45.4 → 0.11 µs | 46.4 → 0.11 µs |
  | Draft step (6 reads) before → after | 3.0 → 0.001 µs | 3.1 → 0.001 µs |

  The per-step counts come from the code (40 layers × 2 reads and × 5 stage strings), not a trace. The expert-group
  read adds one more read per group; that count was not measured. The saving is host time on the inference thread;
  whether it shortens a GPU step depends on the idle ledger (not measured, no GPU session).
  Test: `hot_paths_read_no_environment` (the lint above, plus no eager stage text in those files).

## 5. Low finding

### L15. Open by default; contradictory admin-flags default

- **Evidence (verified):**
  - With no key, `compose.yml:19` passes an empty key. The server binds `0.0.0.0` (`compose.yml:161`) on host networking and only prints a warning (`src/api.rs:1413-1417`). `ww up` refuses only when no env file exists.
  - `/admin/flags` is correctly off on an open server unless `WW_ADMIN_FLAGS=1` (`src/runtime_flags.rs:433-438`). The module doc (`:24`), the `parse_admin_flags` doc (`:412`) and the CONFIGURATION.md "Runtime flags endpoint" bullet still say "default 1".
- **Bounded fix:** refuse a non-loopback bind without a key unless `WW_ALLOW_OPEN=1`, and correct the three texts.

## 6. Other observations (below the cap)

- **Log rotation:** neither `compose.yml` nor the profile sets `logging:` options, and the host has no daemon log configuration. The json-file log grows without bound.
- **`/metrics` schema:** there is no `metrics_schema` field. Only the 94 dashboard fields are pinned (`context_tests.rs:463`).
- **Secrets:** no key leak was found. `ApiConfig` derives `Debug` with `key: Option<String>` (`src/api.rs:61-70`), so a future `{:?}` would print the key. The key comparison is not constant-time (`src/api.rs:873`). `ww client` prints the key into its env lines on stdout, by design.
- **Tests:**
  - `docs/testing.md` says 102 ignored tests; there are 128, one with a bare `#[ignore]` (`src/chat.rs:1659`).
  - `api::live::tests::snapshot_cost` asserts a wall-clock bound in the default suite, so it can flake under load.
  - The sampling kernel's T<1 branch has no test (`native/sample.cu:46-57`).
- **Dependencies:** `tokenizers` default features pull in `onig_sys` and `esaxx-rs` (C/C++ builds) and `indicatif`. `default-features = false` with only the needed features would shrink the build and the advisory surface. Not measured.
- **Deprecated aliases:** every Rust read goes through `crate::env` and every native read through `ds_getenv_flag`, and `reads_go_through_the_alias_helpers` enforces it. The env self-test calls `set_var` while other test threads run (`src/env.rs:203-214`), a latent race under edition 2021.

## Fix status: H2, M6, M9, M10, M13 (2026-12-13, branch `fix/ops-harness-compose`)

Dated correction to this record: these five findings are fixed on the branch (not merged at the time of writing).

| Finding | Status | Fix | Tests |
|---|---|---|---|
| H2 | Fixed | `lib.sh` `install_restore_trap`: harness engine down, `restore_at_exit`, `production_postcheck`, on any exit. The seven drivers, `gate.sh`, `profile.sh`, `perf_capture.sh` and `confidence_trace_boot.sh` install it before `server_up`; `server_up` installs it itself in a top-level script without an `EXIT` trap. `clear_mode3_hang.sh` now applies `restore_at_exit`. Nested drivers (under `gate.sh`) leave the restore to the outer one; `KEEP=1` leaves production down | `tests/test_harness_restore.py`: static check of every stopping driver, plus stub runs (failed boot, `repro196.sh`, `NO_RESTORE=1`, `SERVER=external`, `gate.sh` restoring once, signal, `KEEP=1`, subshell, stale owner) |
| M6 | Fixed | `compose.yml` defaults `WW_TP2_ASYNC_PEER` to `0`, with the Xid 31 reason in a comment. The other base defaults that differ from the profile are features left off, or the base memory sizing (`WW_MOE_CACHE_GIB` 88 with `WW_MOE_HEADROOM_MIB` 4096, `WW_TRANSIENT_POOL_MIB` 4096): no other hazard found | `tests/test_configuration.py` `BaseComposeSafety` |
| M9 | Fixed | The engine fails its boot on a configured disk tier it cannot create, write or lock (`src/prefix.rs` `check_disk_dir`, `disk_unusable`); `WW_PREFIX_DISK_OPTIONAL=1` keeps the old lenient behaviour. `tools/ww up` creates the tier for `WW_RUN_UID`/`WW_RUN_GID` as root and warns when those ids cannot write it | `prefix::tests::unusable_disk_tier_fails_the_boot_unless_optional` (engine cargo test, run on the GPU host); `tests/test_ww.py` `Up` prefix-tier cases |
| M10 | Fixed | `deploy/build-image.sh` never retags `WW_TP2_IMAGE`: without a tag it builds `white-whale:<short sha>`, and moves the moving tags only while the selection is unset or a moving tag; otherwise it prints the `tools/ww switch-image` line. Rebuilding the selected name from a dirty checkout needs `FORCE=1` | `tests/test_ww.py` `BuildImage` (`DRY_RUN=1`); `tests/test_names.py` updated |
| M13 | Fixed | `.github/workflows/ci.yml` (push, pull request, `workflow_call`): Python suite, docs checks, `bash -n`, `cargo test -p ww-top`. `release-image.yml` publishes only after it passes on the release ref; every action is pinned by SHA. The two pack tests are compiled as ignored with the reason when the build found no tokenizer (`build.rs` cfg `ww_pack`) | The workflow itself; [testing, Continuous integration](../testing.md#continuous-integration) |

- Not done from the M13 bounded fix: a CUDA-toolkit job for the engine crate and `rust-toolchain.toml` (the engine crate stays on the GPU host; CI pins Rust 1.100.0 itself).
- `tools/env_rename.py --check` failed on this note's legacy-name examples (`DS4_*`, `DS4_X`); the note is now listed with the other records that name the alias on purpose.

## Status (2026-12-13): H1 and M7 fixed

Fixed on branch `fix/api-liveness` (not merged when written); details and tests in the
[API review status](code-review-api-2026-12-13.md#status-2026-12-13-h1-m1-m6-l4-fixed).

- **H1** (= API review H1): `/health` answers 503 `{"status":"down","reason":...}` after a worker panic or exit, a
  lasting GPU fault or a sticky CUDA error; the process exits non-zero `WW_FAULT_EXIT_SECONDS` (default 30) later.
- **M7:** `main` binds the port with `api::Startup::bind` before `Model::open`; a taken port fails the boot at once
  with a message naming the likely holders. Until the engine serves, `/health` answers 503
  `{"status":"starting","phase":"loading"|"warming"}` and every other route 503 (`retry-after: 5`). No signal handler
  is installed before serving, so SIGTERM during the load stops the process as before. `tools/ww status` prints
  `starting` (with the phase) and `down` (with the reason) apart. Tests: `api::startup::tests` (2),
  `tests/test_ww.py` `test_status_tells_starting_from_down`.

## Status 2026-12-13: H4 and M12 fixed (branch `fix/api-request-semantics`)

Appended record. Details, tests and behaviour changes: [API review status](code-review-api-2026-12-13.md#status-2026-12-13-m2-m3-m4-fixed-m5-documented-branch-fixapi-request-semantics).

- **H4:** fixed together with the API review's M2 and M3. Stops apply to the answer only, and a malformed calls block is answer text, not a 500. Tests cover a stop in the reasoning, in the answer and in a tool argument, plus malformed and unterminated DSML, on every wire.
- **M12:** the Responses wire carries and validates `seed`, `stop` / `stop_sequences`, `n`, `chat_template_kwargs`, `reasoning_effort`, `thinking` and `response_format`, as chat completions does. `stop` is documented as an extension; `n: 2` and `seed: -1` get 400.
