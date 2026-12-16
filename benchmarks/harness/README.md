# Benchmark harness

How to measure **White Whale**, the native Rust + CUDA DeepSeek V4.1 Flash engine, for anyone running a benchmark or an experiment round (images are tagged `white-whale:*`; older `ds4-flash-rs:*` tags stay for the images they name; see the [rename note](../../docs/notes/rename-white-whale-2026-12-09.md)).

- The harness engine runs as container `white-whale-bench` (`docker logs white-whale-bench`) in its own compose project `white-whale-bench` (`lib.sh` `compose()` always passes `-p`; production (`compose.yml`, started by `tools/ww up`) uses project `models`, service `white-whale`, so a harness `compose down` never removes production); production is container `white-whale`.
- Settings and driver variables use the `WW_*` prefix. The pre-rename `DS4_` prefix is retired
  ([names](../../docs/names.md)): exports are not read, and an `ENV=VAL` argument or arm flag with it is refused.
- Images built before the prefix rename (no `io.whitewhale.env-prefix` label) are refused: they would ignore every
  `WW_*` setting. Run them with the pre-rename checkout's own harness (`git worktree add /tmp/ds4-pre-ww 627e0f7`;
  `WT=` only swaps the `tools/` checkout and does not help).

Terms ([C1/C6](../../docs/glossary.md#c1-c6), [prime](../../docs/glossary.md#prime), [wave](../../docs/glossary.md#wave), [bracket](../../docs/glossary.md#bracket), [arm](../../docs/glossary.md#arm), [round](../../docs/glossary.md#round), [identity test](../../docs/glossary.md#identity-test), [TTFT](../../docs/glossary.md#ttft)) are defined in the [glossary](../../docs/glossary.md).

Everything used to produce the numbers in `../experiment-ledger.md` from round 35 on:

- drivers that start a fresh engine with production settings plus per-run overrides;
- the client workloads (`../../tools/*.py`);
- the release gate;
- profiling;
- the analysis scripts.

vLLM reference drivers:

- **Final comparison:** the final White Whale vs vLLM comparison ([BENCHMARKS.md](../../BENCHMARKS.md)) was driven by
  [`../results/agents/final-vllm-20261209/final.sh`](../results/agents/final-vllm-20261209/final.sh) (kept with its
  results): `SERVER=external` drivers plus `tools/long_decode.py --external` and `tools/six_streams.py --baseline` for vLLM.
- **App fixture:** the app-fixture reference (planning / default sets) uses [`vllm_reference.sh`](vllm_reference.sh) ([Comparing with vLLM](#comparing-with-vllm)).

## Requirements

- The engine image under test (build per the top-level README) and its Compose files (this repo).
- Two inference GPUs as in `deploy/profiles/tp2-prefill.yml`, Docker Compose, `nvidia-smi`, Python 3.
- An env file with the server API key and any machine setup:
  - the key: `WW_API_KEY=...` (or `LITELLM_MASTER_KEY=...` / `DSV41_API_KEY=...`);
  - machine setup: `WW_GPUS`, `WW_MODEL_DIR`, `WW_PORT`, ... (see `deploy/.env.example`);
  - which files: `deploy/.env`, plus the file its `WW_ENV_FILE` line names (that one wins), or only `$WW_ENV_FILE`
    when the shell sets it (`tools/ww_env.sh` `ww_env_files`);
  - Compose reads them with `--env-file`, as `tools/ww` does.
- Where the key goes ([key handling](#key-handling)): `lib.sh` `load_key` resolves it into `API_KEY`; clients read it
  from the environment, curl from a private header file. It never appears on a command line.
- Optional: Nsight Systems (`profile.sh`), `perf` with `kernel.perf_event_paranoid <= 1`
  (`perf_capture.sh`), the vLLM recipe's sandboxed quality probe (`quality.sh`).
- Run scripts with `env -u SHELLOPTS bash <script>` if your login shell exports `SHELLOPTS`
  (its `onecmd` option makes a child `bash script.sh` run only the first line and exit 0); otherwise plain
  `./script.sh` works.

## Configuration

Harness-only variables (the full list with `WW_GPUS`, `WW_PORT`, `WW_BASE`, `WW_EXTRA_COMPOSE` and the `warm_bracket.sh` names is in [CONFIGURATION.md, Harness variables](../../CONFIGURATION.md#harness-variables); machine setup names such as `WW_GPUS`, `WW_MODEL_DIR` and `WW_PORT` are in [Setup variables](../../CONFIGURATION.md#setup-variables) and are read from `WW_ENV_FILE`):

| Variable | Default | Meaning |
|---|---|---|
| `WW_IMAGE` | (required) | Engine image under test, e.g. `white-whale:latest` (production, = `white-whale:013676d`) or a candidate `white-whale:<sha>`; images without the `io.whitewhale.env-prefix=WW_` label are refused |
| `WW_BENCH_OUT` | `benchmarks/harness/out` | Output directory (raw JSONL, server logs, `summary.log`); its `prefix-scratch/` is the run's private prefix tier |
| `WW_ENV_FILE` | the `WW_ENV_FILE` line of `deploy/.env`, then `deploy/.env` | API key and machine-setup file (`--env-file` for Compose); kept when production is restored |
| `WW_PROD_CONTAINER` | `container_name` of `compose.yml` (`white-whale`) | Production container. Stopping production (`STOP_PRODUCTION=1`, `server_up`) runs `tools/ww down`, then `docker stop` + `rm` for any production container left |
| `WW_RESTORE_CMD` | `tools/ww up` | Restores production after a run (the restore rule below), with every harness setting stripped |
| `WW_SESSION_DIR` | `WW_BENCH_OUT` | Holds the `production-stopped` marker that `stop_production` writes; exported, so nested drivers share their caller's. Give every run of a multi-run session the same directory |
| `NO_RESTORE` | (unset) | `1`: never restore production at the end of the run (only an expired hold with `RESTORE_IF_EXPIRED=1` still does) |
| `KEEP` | (unset) | `1`: the cold-boot drivers leave their engine running at the end; production then stays down (it would meet that engine on the same GPUs and port), recorded in `restore.log` |
| `WW_CPUEXP_DIR` | `$WW_MODEL_DIR/recipe/cpuexp/build` | Mounted at `/cpuexp` for `WW_CPU_EXPERTS=1` experiments |

### Key handling

Every process's command line is readable by every user on the host (`ps`, `/proc/<pid>/cmdline`), for as long as
it runs: a 900 s request would expose the key for 15 minutes. So the key never goes into an argument list.

| Step | How |
|---|---|
| Source | `load_key` (`lib.sh`): `API_KEY`, then the first non-empty `WW_API_KEY` / `LITELLM_MASTER_KEY` / `DSV41_API_KEY` from the environment, then from the `WW_ENV_FILE` files (`tools/ww_env.sh` `ww_api_key`); empty for an open server |
| Python clients | Read `API_KEY` / `WW_API_KEY` from the environment (`tools/ww_env.py`); no `--api-key` options. `mock_engine.py --key` takes `env:NAME` or `file:PATH` |
| curl | A private header file, `$AUTH_HDR` ([curl header file](#curl-header-file)); open server: no file, plain curl |
| Cleanup | `auth_cleanup` in the driver's `EXIT` trap removes the file; a nested driver writes and removes its own |
| Saved outputs | `scrub_key FILE...` (`lib.sh`) replaces the key with the text `$API_KEY` |
| Check | `tests/test_harness_keys.py` fails on a key variable in a curl `Authorization` / `x-api-key` header, an `--api-key` / `--key` option or a grep / sed argument, in the scripts and current docs (dated records excluded) |

<a id="curl-header-file"></a>The curl header file:

- `auth_header_file` (`tools/ww_env.sh`, sourced by `lib.sh`) writes `Authorization: Bearer` and `x-api-key` lines
  to a mode-0600 file.
- The file sits in a private `mktemp -d` directory under `$XDG_RUNTIME_DIR` (else `$TMPDIR`, `/tmp`); the function
  exports its path as `AUTH_HDR`.
- `ww_curl ARGS...` runs `curl -H @"$AUTH_HDR" ARGS...` (curl 7.55 or newer).

**Restore rule** (`lib.sh` `restore_at_exit`, since 2026-12-13): every harness run ends with production running on
the production host. At the end of the run (normal exit, error or signal), `tools/ww up` restores production whenever
it is not running and this is the production host. It counts as the production host when any of these holds:

- the production checkout (`WW_PROD_REPO`) has `deploy/.env`;
- the run was started with `STOP_PRODUCTION=1`;
- a production container was stopped earlier in the session (the `WW_SESSION_DIR` marker).

Production's state at the run's start no longer matters. Session T left it down for 2 h 10 min because a later boot
found it already stopped by an earlier one.

| Setting or output | Effect |
|---|---|
| `NO_RESTORE=1` | Never restores (nested runs under a session driver use it) |
| `RESTORE=always` | Restores on any host |
| `<out>/restore.log` | The decision and the outcome (`RESTORE-FAILED` + a stderr line on failure) |
| Last line of every driver | `production: up` or `production: DOWN` (`tools/ww status`) |

Which trap applies the rule (since 2026-12-13, ops review H2; `tests/test_harness_restore.py` checks that every
driver calling `server_up` or `stop_production` installs one first, and runs the drivers against a failing stub boot):

| Trap | Drivers |
|---|---|
| `lib.sh` `install_restore_trap`: harness engine down, `restore_at_exit`, `production_postcheck` | `decode.sh`, `quality.sh`, `mixed.sh`, `long_ctx.sh`, `prompts.sh`, `agent_tail.sh`, `repro196.sh`, `gate.sh`, `profile.sh`, `perf_capture.sh`, `confidence_trace_boot.sh`; any other script that calls `server_up` (below) |
| The driver's own `EXIT` handler, which calls `restore_at_exit` (the driver sets `HARNESS_RESTORE_ARMED=1` beside its `trap`) | `warm_bracket.sh`, `verify_rows.sh`, `prefix_share.sh`, `prefix_grid.sh`, `vllm_reference.sh`, `turn_ttft.sh` (end-of-step rule below), `clear_mode3_hang.sh` |

`server_up` never stops production in a script without the rule (since 2026-12-13, [ops review pass 2, N1](../../docs/notes/code-review-ops-pass2-2026-12-13.md#n1-the-server_up-restore-fallback-misses-session-scripts)):

- In a script that has not armed it (no `install_restore_trap`, no `HARNESS_RESTORE_ARMED=1`), `server_up` installs the trap itself.
- An `EXIT` trap the script already has (`trap auth_cleanup EXIT`, a session script's cleanup) is chained: it runs first, in a subshell, with the run's exit status in `$?`; an `exit` in it cannot skip the restore. `lib.sh`'s own `measure_clear` trap is replaced (`restore_at_exit` clears the markers).
- In a subshell of an unarmed script it refuses (exit 1) before stopping production: a subshell's trap would restore production as soon as the subshell ends.

After arming (since 2026-12-13, [ops review pass 3, R2](../../docs/notes/code-review-ops-pass3-2026-12-13.md#r2-the-restore-trap-can-still-be-skipped-by-the-script)):

- **Never set an `EXIT` trap after `server_up` or `install_restore_trap`;** add cleanup with `harness_at_exit <cmd>`. It runs before the restore, like a chained trap.
- A `trap BODY EXIT` in the arming shell is routed to the same place (`lib.sh` defines a `trap` function): it replaces the script's own cleanup, never the restore. Subshells and other signals get the builtin.
- The handler runs with `set +eEu` and no `ERR` trap, and a finished pid in `HARNESS_BG_PIDS` is not an error: `set -e`, `pipefail` or an `ERR` trap that exits cannot end it before the restore.

`turn_ttft.sh` end-of-step rule (since 2026-12-13, [ops review pass 2, N2](../../docs/notes/code-review-ops-pass2-2026-12-13.md#n2-turn_ttftsh-intermediate-steps-leave-production-down)):

| After the step | Production |
|---|---|
| A held boot runs (`boot`, client steps, `pair`) | Down; the hold restores it when it expires (`HOLD_MAX_S`, `RESTORE_IF_EXPIRED=1`), or `STEP=release` / `STEP=end` |
| `CHAIN=1`, step succeeded, no held boot (`guard`, `cold`, `seed`, `release`, `select`) | Down: an explicit opt-out, like `NO_RESTORE=1` ([details](#chain1-steps)) |
| Every other step (`end`, a failing step, a step without `CHAIN=1`) | The restore rule, at once |
| A step refused by its checks, or `STEP=report` | Untouched ([details](#refused-steps)) |

<a id="chain1-steps"></a>After a successful `CHAIN=1` step without a held boot:

- Production stays down until the next step without `CHAIN=1` or a manual `tools/ww up`.
- The last line is `production: DOWN (CHAIN=1)`.
- Nothing restores it later: the detached idle restorer was removed on 2026-12-13
  ([pass 3, R3 / R4](../../docs/notes/code-review-ops-pass3-2026-12-13.md#r3-a-refused-step-cancels-the-idle-restorer)).

<a id="refused-steps"></a>A refused step exits 2. The checks that refuse it: a bad argument, no `WW_BENCH_OUT`,
`FAULT`, no `WW_IMAGE`, image missing, no key, a used `BOOT=` name, no pick, no held boot. For such a step, and for
`STEP=report`:

- Production is never stopped (the checks run first) and never started (another session may hold it down).
- The last line is still `production: up|DOWN`.
- After a `CHAIN=1` step (`<out>/CHAIN-DOWN`) the last line is `production: DOWN (CHAIN=1 from the previous step)`.
- Exception: `STEP=end` needs no `WW_IMAGE` and applies the restore rule even when refused
  ([pass 4, S3](../../docs/notes/code-review-ops-pass4-2026-12-13.md#s3-a-refused-step-after-chain1-leaves-production-down-without-a-word)).

- **Nested drivers:** a driver started by another driver that installed `install_restore_trap` (`gate.sh` runs six
  of them) only takes its own engine down. The outer driver restores once at its end, so production does not boot
  between phases. `restore.log` records `nested under <pid>`.
- **`KEEP=1`:** the engine stays up for inspection and production is not restored (`production: DOWN`).
- **`SERVER=external`:** the driver never stops production, so it installs no trap and prints no `production:` line.

- Engine settings come from `production.env` (the current TP2 production settings: r82's, under the `WW_*` names).
- Identity pin: every harness boot runs with `WW_THINK_STYLE=none` (`lib.sh` `HARNESS_PINS`, applied after
  `production.env` and before the `ENV=VAL` arguments; `warm_bracket.sh` also lists it in `SESSION_ENV`, and the cold
  gate arms carry it).
  - Why: production injects the terse reasoning style (API.md "Reasoning style"), which changes every thinking prompt,
    so the stored greedy references (r82, the planning hashes, `PRIME_REF`, `NEEDLE_REF`, the app fixture) are valid
    only with the style off: `C` arms stay comparable to them.
  - To measure the style, pass `WW_THINK_STYLE=terse` (a driver argument, `BOOT_ENV`, or an arm flag: `plan` warns that
    such an arm's hashes differ by design) or use the client side (`app_build.py --think-style terse`, hash key
    `task~terse`); the engine does not inject twice.
  - The tools also name the style in every request (`think_style`: `app_build.py` and `needles.py` always,
    `needle_hash.py` always `none`, `quality_system.py` when `QUALITY_THINK_STYLE` is set; use
    `QUALITY_THINK_STYLE=none` to pin it), so their plain runs stay plain against a terse-default engine such as
    production.
- Identity pin: every harness boot also runs with `WW_PREFIX_TURN_STEPS=0` (`HARNESS_PINS`, since session L,
  2026-12-11).
  - Why: production runs turn-boundary tail steps, which give a prompt with an assistant start in its last chunk a new
    cold schedule. The planning digest becomes `04b240a7b7a0` (flag off `61da3309f2d4`; the 1214 pack, 2026-12-14; on
    the 1017 pack `c72046787758` / `2bb91304ddcd`), and 5 of the 6 coding-prime texts change, which would fail `A1` and
    the C1 / C6 references.
  - To measure production's schedule, pass `WW_PREFIX_TURN_STEPS=1` (`turn_ttft.sh` arms B / K / I set it).
  - Turn-step references (`turn1`, since session M, 2026-12-11): a `warm_bracket.sh` boot with
    `BOOT_ENV=WW_PREFIX_TURN_STEPS=1` checks the coding rows against `A1_TURN1` instead of `A1` (`warm_bracket.py`;
    `session.json` `ref_set`). Five of the six rows differ by design (1017: agents 1–5; 1214: agents 0 and 2–5). The
    prime (six 404k), the 25k signatures and the needle are the same as flag off.
  - An image or flag change that moves the turn-step texts: set `A1_TURN1 = None` once. The session's
    `prime-coding` pass then becomes the reference (record mode, written to `session.json` `refs`). Copy it into
    `A1_TURN1`. The 1214 set was recorded in session pack-1214 (boot F) and frozen after a second boot (session
    pack-1214-inv, 2026-12-15).
- New checkpoint or intended output change (`WW_REF_RECORD=1` in the driver's environment, since 2026-12-14): the
  session's prime, `prime-coding` and `prime-25k` passes and its first `needle` phase become the references
  (`session.json` `refs`, `arms.jsonl`) instead of being checked. Copy them into `PRIME_REF`, `A1`, `REF25` and
  `NEEDLE_REF` (and `tools/needle_hash.py`), then confirm them on a second boot without the variable. The 1214 values
  came from session pack-1214's boot I1 and were confirmed on boot I2
  ([report](../reports/session-pack-1214-20261214.md)).
  - Runtime arms that flip `WW_PREFIX_TURN_STEPS` are not covered: the set follows the boot value.
- Benchmark containers use `restart: "no"` so a host reboot leaves the two inference GPUs available for the production
  service. Discard any incomplete benchmark arm after a restart and begin again with its private prefix tier empty.
- Every driver accepts `ENV=VAL` arguments, applied last, so they always win, e.g.
  `./long_ctx.sh hr2048 WW_MOE_HEADROOM_MIB=2048`.
- `override.yml` (generated by `gen_override.py`) passes all settings into the container; regenerate it after editing
  `production.env`.

## Drivers

| Script | Measures |
|---|---|
| `decode.sh <label>` | Agentic code-edit decode (`edit_scaling.py`, 25.6k-token edits), `CLIENTS` (default `"4 6"`; `gate.sh` passes `"1 4 6"`), `WAVES`, `VARY=7`. Aggregate tok/s per client count. The decode matrix (C1–C6 at one context per call) adds `FUNCTIONS=<n>` (module size: 112 / 700 / 894 / 3,360 / 10,080 ≈ 4k / 25.6k / 32.8k / 131k / 400k tokens), `DISTINCT=1` (a module per client, no shared prefix), `MAX_TOKENS` and `PRIME=1` (one untimed cold wave first); tables: `analysis/decode_matrix.py` ([session decode-matrix](../reports/decode-matrix-20261216.md)) |
| `long_ctx.sh <label>` | N concurrent long contexts primed, then concurrent ~800-token essays (`long_ctx_decode.py`). `WORDS=127000` ≈ 400k tokens, `32000` ≈ 100k. Prime seconds, aggregate decode tok/s, request errors, GPU faults. `SAMPLE=1 WORDS=32000 WAVES=1` is the essay → 6 × 100k out-of-memory check |
| `mixed.sh <label>` | Three waves of 6 × 100k decode, then 6 × 400k prompts and a decode wave: catches state-dependent slowdowns and the async-peer GPU fault |
| `prompts.sh <label>` | Cold single-request time to first token / prefill tok/s after a warm-up prompt. `PROMPTS="160000,<seed>"` ≈ 505k tokens; default ≈ 60k and 196k |
| `repro196.sh <label> <runs>` | Stability: one cold 196k prompt per fresh server, GPU-fault (Xid) count |
| `agent_tail.sh <label>` | Agent turn after a busy wave: one 6-client wave, then fresh ~1k–16k-token prompts (TTFT each), then decode again |
| `quality.sh <label>` | GSM8K-200, HumanEval-164 (external probe) and needle retrieval at ~100k / ~400k |
| `gate.sh <label>` | Release gate, in this order: `quality.sh`, `repro196.sh` (5 runs), `prompts.sh` at 505k, `mixed.sh`, the essay → 6 × 100k check (`long_ctx.sh`) and `decode.sh` (`CLIENTS="1 4 6"`); it does not run `agent_tail.sh`. About 1.5 h (estimated from the phases, not timed) |
| `profile.sh <label>` | Nsight capture of 6 × 400k decode (`DELAY=218`, `DUR=6`; see the profile-timing pitfall below: 218 s is calibrated for an older, slower prime) plus the analyses below |
| `perf_capture.sh <label>` | Host CPU profile (perf, DWARF stacks) during 6 × 400k decode, with symbol resolution |
| `warm_bracket.sh [--dry-run\|--mock] ARM...` | Warm bracket: one boot + one prime, then per arm a runtime flag flip (`/admin/flags`), C6/C1 404k coding + 25k C6, per-arm deltas, hashes, Xid, verdict vs neighbouring controls (section below) |

`SERVER=external` makes `decode.sh`, `long_ctx.sh`, `prompts.sh`, `agent_tail.sh` and `quality.sh` use whatever
already serves on `$WW_BASE` (default `127.0.0.1:8001`) instead of starting the engine. `mixed.sh`, `repro196.sh` and
`warm_bracket.sh` always start their own engine.

Every driver in the table that starts its own engine stops production first and restores it at its end, on any exit
path, through the trap listed under the [restore rule](#configuration); its last line is `production: up|DOWN`.

## GPU job lock

One GPU job at a time: every harness boot and every GPU test target holds the lock file `WW_GPU_LOCK` (default
`/tmp/ds4-gpu-job.lock`). Since 2026-12-13 ([ops review pass 6, U1 / U2](../../docs/notes/code-review-ops-pass6-2026-12-13.md#u1-libsh-drivers-boot-without-the-gpu-lock))
one mechanism takes it for all of them.

| Part | How |
|---|---|
| Where | `lib.sh` `gpu_lock_take` (on `tools/ww_env.sh` `ww_gpu_lock`), called by every booting driver ([callers](#gpu-lock-callers)) |
| GPU tests | `tools/test_gpu.sh` passes the same file to `tools/ww_build.sh` (`WW_BUILD_TEST_LOCK`), which takes it with the same call before the test gate |
| Reentrant | A process that already holds the lock, or whose ancestor holds it, proceeds ([reentrancy](#gpu-lock-reentrancy)) |
| Refusal | Held by an unrelated process: exit 75, and the run stops, takes down and restores nothing ([refusal](#gpu-lock-refusal)) |
| Restore | `restore_at_exit` starts production only while the run can hold the lock ([restore](#gpu-lock-restore)) |
| Helpers | A background helper of a lock holder keeps none of its descriptors ([helpers](#gpu-lock-helpers)) |
| Manual restore | `tools/ww up` refuses with exit 75 while `white-whale-bench` runs or another job holds the lock ([manual restore](#gpu-lock-manual-restore)) |

<a id="gpu-lock-callers"></a>**Callers:**

- `server_up` and `stop_production` call `gpu_lock_take` first, before production is stopped, so every driver that
  boots through `lib.sh` holds the lock.
- `warm_bracket.sh`, `vllm_reference.sh` and the session drivers (`prefix_grid.sh`, `verify_rows.sh`,
  `prefix_share.sh`, `gate.sh`) call it at their start.
- `turn_ttft.sh` calls it before each step that boots.

<a id="gpu-lock-reentrancy"></a>**Reentrancy.** The lock counts as held already in two cases:

- A descriptor of the process names the file and holds it (`WW_GPU_LOCK_FD`, exported by the taker; `flock FILE cmd`).
- A process that holds it is an ancestor: a live process with a descriptor whose `/proc/<pid>/fdinfo` shows the
  `FLOCK` (the open file description that holds the lock).
- Since 2026-12-14 the check no longer uses the pid `/proc/locks` records, which is only the taker
  ([pass 8, W5](../../docs/notes/code-review-ops-pass8-2026-12-13.md#6-fixed-2026-12-14-branch-fixops-pass8)).
- So nested drivers, the guards' `warm_bracket.sh` and Python-launched drivers proceed.
- The owner line in the file (`pid=… comm=… since=…`) is for people: no decision reads it (since 2026-12-13,
  [ops review pass 7, V1](../../docs/notes/code-review-ops-pass7-2026-12-13.md#v1-the-ancestor-rule-trusts-a-truncatable-owner-record)).

<a id="gpu-lock-refusal"></a>**Refusal.** When an unrelated process holds the lock:

- The run exits 75 with the live holders' pids and command names, never their arguments.
- A process that inherited a dead taker's descriptor is named too.
- The run stops nothing, takes no harness engine down and restores nothing (`restore.log` records it).

<a id="gpu-lock-restore"></a>**Restore:**

- `restore_at_exit` waits up to `WW_GPU_LOCK_RESTORE_WAIT_S` (120 s) for a released hold, and never starts production
  onto cards another GPU job holds.
- A `white-whale-bench` still running under no live job (a hold killed without its trap) goes down first.
- One that stays up leaves production `DOWN` with the reason
  ([pass 7, V2](../../docs/notes/code-review-ops-pass7-2026-12-13.md#v2-the-restore-rule-starts-production-beside-an-orphaned-harness-engine)).

<a id="gpu-lock-helpers"></a>**Helpers:**

- A driver killed by pid leaves no helper holding the lock, because helpers keep none of its descriptors.
- `lib.sh` `harness_bg CMD...` starts every background loop (`vram_sampler`, `verify_rows.sh`'s `poller`): it runs
  `ww_close_inherited_fds` first and records the pid in `HARNESS_BG_PIDS`.
- A static test rejects a bare `&` loop
  ([pass 8, W3](../../docs/notes/code-review-ops-pass8-2026-12-13.md#w3-the-sampler-and-poller-helpers-keep-the-lock)).
- `hang/hang_watchdog.sh` closes its own
  ([pass 7, V3](../../docs/notes/code-review-ops-pass7-2026-12-13.md#v3-the-hang-watchdog-inherits-the-lock-and-can-hold-it-forever)).

<a id="gpu-lock-manual-restore"></a>**Manual restore:**

- `tools/ww up` holds the lock for its compose call.
- The restore rule's own `tools/ww up` passes as the lock holder's descendant (`production_env` keeps `WW_GPU_LOCK`).
- `--force` overrides the refusal
  ([pass 8, W4](../../docs/notes/code-review-ops-pass8-2026-12-13.md#w4-toolsww-up-starts-production-beside-a-running-harness-engine)).

A session script that runs several drivers or GPU tests takes the lock once and keeps it, so no other job enters
between its steps:

```sh
exec 9>>"${WW_GPU_LOCK:-/tmp/ds4-gpu-job.lock}"; flock 9; export WW_GPU_LOCK_FD=9   # or: source tools/ww_env.sh; ww_gpu_lock "$WW_GPU_LOCK"
env -u SHELLOPTS bash benchmarks/harness/decode.sh a    # inherits fd 9: proceeds
env -u SHELLOPTS bash tools/test_gpu.sh some_test       # the test gate inherits it too
```

- Open the file with `>>`, not `>`. A `>` empties the owner line, which is there for people reading the file; the
  lock decisions come from the kernel's table, so a `>` breaks nothing else.
- `tools/ww_measure.py run` passes `WW_GPU_LOCK_FD` down.
- A helper the session starts in the background (`cmd &`) inherits the descriptor and keeps the lock alive after the
  session exits. Start such helpers after `exec 9>&-` in a subshell, or have them close every inherited descriptor as
  `hang/hang_watchdog.sh` does (`source tools/ww_env.sh; ww_close_inherited_fds`).

## Builds beside a GPU session

Builds on the workstation run through `tools/ww_build.sh` ([AGENTS.md, "Build and test"](../../AGENTS.md#build-and-test)),
which freezes them while a benchmark is in a timed window. So builds may run during a GPU session, between its
windows, and never compete with a measurement for CPU, memory bandwidth or disk.

| Part | How |
|---|---|
| Window marker | `lib.sh` `measure_begin <label>` / `measure_end` (Python: `tools/ww_measure.py` `window()`; session scripts: `python3 tools/ww_measure.py run <label> -- <cmd>`) add / remove this process's line in `/tmp/ww-measuring` (`WW_MEASURING_FILE`): `pid=… session=… label=… driver=… since=…` |
| Nesting, cleanup | A per-process depth counter; a line counts only while its pid lives ([nesting](#window-nesting)) |
| Handshake | `measure_begin` returns once every running build reports frozen (`/tmp/ww-build.d`, at most `WW_MEASURE_ACK_S`, 30 s; usually one 2 s poll), so no build overlaps the window's start |
| Freeze | The wrapper polls every 2 s and freezes its scope (`systemctl --user freeze`, cgroup v2; else `cgroup.freeze`, else SIGSTOP of the process group); it thaws 10 s after the last window closed, so back-to-back phases do not thaw it |
| Frozen memory | A frozen build keeps its memory: at most the 32 GiB cap (all builds together), which the kernel may swap out under pressure |
| Protocol marker | A driver that sources `lib.sh` writes its line to `/tmp/ww-measuring-protocol` at start. While a harness engine (`white-whale-bench`, or the vLLM `dsv41-flash-exl3`) runs and no live protocol line exists, builds wait as before (a session started from an older checkout) |
| Old lock | Builds wait while a session holds `/tmp/ww-cargo.lock`, and hold it shared while they run (transition period) |
| Own caller's window | A window held by one of the wrapper's ancestors neither delays nor freezes the build ([own window](#own-callers-window)) |
| Bounded wait | A wrapper that waited `WW_BUILD_MAX_WAIT_S` (default 7200 s) for a start gives up with exit 2 and the reason |
| Test runs | `cargo test` compiles frozen in windows, then runs its tests unfrozen once no GPU session is in progress ([test runs](#build-test-runs)) |
| Killed wrapper | A watchdog (own session and scope) waits for the wrapper and cleans up after it ([killed wrapper](#build-killed-wrapper)) |
| Checkout | The source guard keys on the checkout the command builds: a `--manifest-path` directory, else the repository of the first `*.sh` argument, else the working directory ([N5](../../docs/notes/code-review-ops-pass2-2026-12-13.md#n5-the-source-guard-keys-on-the-wrong-checkout)) |

<a id="own-callers-window"></a>**Own caller's window.** Example: a session script that builds inside its own
`ww_measure.py run` window. That window protects the build's caller, not a measurement, so the build goes ahead; the
wrapper logs it once ([N7](../../docs/notes/code-review-ops-pass2-2026-12-13.md#n7-a-build-inside-its-own-callers-window-waits-forever)).

<a id="window-nesting"></a>**Nesting and cleanup:**

- Only the outermost `measure_begin` / `measure_end` pair edits the file; `measure_end` at depth 0 is a no-op.
- `restore_at_exit` and the default exit trap run `measure_clear`.
- `restore_at_exit` closes the windows first and removes the protocol line last, once production is up or known DOWN
  ([pass 4, S4](../../docs/notes/code-review-ops-pass4-2026-12-13.md#s4-the-gpu-tests-can-start-on-cards-production-is-booting-on)).
- A line counts only while its pid lives, so a killed driver blocks nothing.

<a id="build-test-runs"></a>**Test runs:**

- `cargo test` compiles first (`--no-run`, frozen in windows).
- It then runs its tests unfrozen once no GPU session is in progress: no window and no live protocol driver, so a gap
  between two windows does not count. A freeze stops test threads, not their clocks
  ([pass 3, R5](../../docs/notes/code-review-ops-pass3-2026-12-13.md#r5-the-unfrozen-test-phase-overlaps-later-windows)).
- `WW_BUILD_TEST_GATE` (a command; `tools/test_gpu.sh` passes its GPU-free check) runs after that wait, right before
  the tests.
- `WW_BUILD_NO_FREEZE_TESTS=0`: one phase.
- `tools/test_all.sh` waits (`--wait-windows`) before its Python and mock steps
  ([N8](../../docs/notes/code-review-ops-pass2-2026-12-13.md#n8-frozen-test-runs-fail-on-their-own-timeouts)).

<a id="build-killed-wrapper"></a>**Killed wrapper.** When the wrapper dies without its exit trap (SIGKILL,
systemd-oomd):

- the watchdog stops the build, frees the locks and logs to `/tmp/ww-build.d.orphans.log`;
- `--status` lists missed orphans, and the next wrapper stops them
  ([N6](../../docs/notes/code-review-ops-pass2-2026-12-13.md#n6-a-killed-wrapper-orphans-its-build)).

Timed windows per driver (`tests/test_harness_measuring.py` checks that every measuring driver has them, paired, with
no boot or build inside):

| Driver | Timed window | Outside (builds may run) |
|---|---|---|
| `warm_bracket.sh` / `.py` | Every arm phase (`c6`, `c1`, `25k`, `app`, `app-short`, `plan1`); the whole `HOLD=1` hold (the work against a held engine is not known; `HOLD_MEASURE=0` for callers that mark their own) | Boot, prime steps, flag flips, drains, `pre`, `needle` (identity only), report |
| `turn_ttft.sh` | Each client step, `pair` chain, `cold` / `seed` re-send; its boots hold with `HOLD_MEASURE=0`; `guard` runs `warm_bracket.sh` | Boot, release, select, report, end |
| `prefix_share.sh` | Each fixture / app client run (`client()`), the guard's shared 404k run (also inside the guard hold) | Boots, warm-up requests, finish checks |
| `verify_rows.sh` | Each client run, including the greedy planning run: it is the identity gate and also the step-time sample of the fit; the nsys capture from client start to `nsys stop` | Boots, warm-up, sqlite export and analysis |
| `prefix_grid.sh` | The app first pass of every arm | Boots, `select`, the cold identity re-sends, the guard boot (its phases are windows in `warm_bracket.py`) |
| `vllm_reference.sh` | Every arm (`vllm_nsys_arm.sh` runs inside one) | vLLM boot, warm-up |
| `decode.sh`, `prompts.sh`, `mixed.sh`, `repro196.sh` | The client runs (`decode.sh`: `PRE` and the waves; `prompts.sh`: `PROMPTS`, not the 5k warm-up) | Boot, log save, summary |
| `long_ctx.sh` | `long_ctx_decode.py` (prime + essays: the restore / essays fixtures) | Boot, `SAMPLE` essays (expert-cache fill) |
| `agent_tail.sh` | The whole arm after the warm-up prompt (the busy wave conditions the tails) | Boot, warm-up |
| `profile.sh`, `perf_capture.sh` | Client start to the end of its waves (the capture sits inside) | Boot, export, symbolisation, analysis |
| Not timed | `quality.sh` (correctness only), `gate.sh` (runs the drivers above), `confidence_trace_boot.sh` (trace boot), `clear_mode3_hang.sh` (hang clearance) | Everything |

## Warm bracket mode (`warm_bracket.sh`)

A cold-boot bracket arm (`abx` in the session drivers) costs ~10 min:

- boot ~1.3 min;
- six-stream 404k prime ~3.5 min;
- then the C6 coding phase recomputes the six 404k prompts cold again in its warm-up wave (~3.5 min);
- then ~1.5 min of measured phases.

Warm mode boots once, primes once, and runs every arm on the same server by flipping flags through the engine's
runtime-flags endpoint (`feature/runtime-flags`):

```bash
WW_IMAGE=white-whale:<candidate> STOP_PRODUCTION=1 env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh \
  C X1:WW_SPLIT_ARGMAX=0 X2:WW_UPLOAD_STREAM=attn C X3:WW_FAST_ATTN_V2=0 X4:WW_INDEX_SELECT_RADIX= C
env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh --dry-run C X1:WW_FOO=1 C   # plan + exact curl payloads
env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh --mock C X1:WW_MOCK_SPEED=0.9 C   # CPU-only, fake engine
```

- **Arms** (run order):
  - `C` = control (`POST /admin/flags/reset`, boot values).
  - `NAME:FLAG=VAL[,FLAG=VAL]` = reset, then `POST /admin/flags {"set": {...}}` (`VAL` empty = unset; a token
    without `=` continues the previous value, e.g. `WW_UPLOAD_STREAM=attn,route`).
  - `GATE:NAME:FLAG=VAL[,...]` = not run warm, written into the cold gate script.
  - Recommended order `C / X1 / X2 / C / X3 / X4 / C`.
  - Every arm's flags must be in the endpoint's `switchable` list; the session checks this right after boot and
    aborts before the prime otherwise.
- **Session** (`benchmarks/results/agents/warm-<ts>/` or `WW_BENCH_OUT`):
  - One boot with `production.env` + `WW_STEP_TIMING=1 WW_MOE_STATS=0` (+ `BOOT_ENV`), GPU core dumps
    (`core-compose.yml`, `CORES=1`) and the hang watchdog; either adds `WW_FAULT_EXIT_SECONDS=0`
    ([hang capture](#hang-and-fault-capture-hang)).
  - Prime once: `six_streams.py` 404k (6/6 hashes vs the reference), one C6 coding pass and one 25k pass, so every
    arm, including the first, starts from the same restored prefixes.
  - Per arm: drain, reset, set, `GET /admin/flags` must show exactly boot values + the arm's set (generation
    recorded), drain, `/metrics` snapshot, then `PHASES`.
  - Phases (default `c6,c1,25k`): `long_decode.py --clients 6 --output 768 --rounds 2`, `--clients 1 --rounds 2`,
    `edit_scaling.py --clients 6 --waves 2 --vary 7`.
  - Optional `pre` first: a C6 `--rounds 1` warm-up pass after the flip that absorbs the arm's first-use costs,
    hash-checked but never used for a verdict (r77 ran every kernel bracket as `PHASES=pre,c6,c1,25k`).
  - After every phase: a `/metrics` snapshot (`runtime_flags_generation` must stay at the arm's generation) and
    Xid / fatal-line / hang / container checks.
  - Per arm and phase, the report records:
    - counter deltas (batch steps, fills, arena v2, hop fusion, upload stream, split argmax, meminfo cache, spec-k,
      prefix reuse);
    - C1 step ms (decode span / batch steps), C6 step ms, C6 forward ms and rows/step (step timing), tokens/step,
      25k tok/s, VRAM floor;
    - row hashes vs the frozen references (prime, A1 per client, `e0-e2-20261205/C2-c6-25k-c6.jsonl`);
    - [Xid](../../docs/glossary.md#xid) before/after, recovery lines.
- **100k needle phase** (`needle`, r79, optional: `PHASES=pre,c6,c1,25k,needle`):
  - `tools/needle_hash.py` sends the `needles.py` prompts of seed 3901 (32,000 words, ~101k tokens, depths 0.3 and
    0.95, 400 tokens, greedy).
  - The phase compares each depth's (content, reasoning) hash with `NEEDLE_REF`, the r68c output class (depth 0.3:
    `e3b0c44298fc` / `061524684184`, empty at the 400-token limit; depth 0.95: `4a6fdf5d7a52` / `c7a81ed537b4`).
    Identity only (no verdict metric; ~25 s).
  - The prime, coding and 25k references do not see prompt-path GEMM algorithm changes: r76's 8 MiB cuBLAS
    workspace moved exactly these two outputs (`reports/r78-...` section 1) and passed every other fixture.
  - In a warm session only the first computation is cold (r79: 20 s, nothing reused); later arms (and later
    sessions on a warm tier) restore the stored prompts almost entirely (r79: 202,368 of 202,383 prompt tokens
    reused, 3 s), so they check the decode path and the last few prompt rows only.
  - Boot-level settings (workspace, chunk, prefill flags) need a cold boot: use the cold driver below.
- **Output**:
  - Files: `runner.log`, `session.json` (boot flags, switchable list, boot/prime times, whether the prime restored),
    `arms.jsonl`, `<arm>/` (phase JSONL, metrics snapshots), `bracket.txt` (table: C1 step ms, C6 forward and step
    ms, 25k tok/s, tokens/step, rows/step, fills, hashes, Xid delta, generation, verdict) and `summary.json`.
  - Verdict per arm: `beats both neighbouring controls` (better than the previous and the next control on at least
    one of C1 step ms / C6 ms / 25k tok/s and worse than both on none), `mixed`, `worse than both`,
    `not better than both`, `invalid` (hashes differ or fault), `no-bracket` (a control is missing on one side).
  - `report` also prints the control spread (the session's noise band) and marks a win that is not larger than that
    spread on any metric as `(within control spread)`; such an arm still gets a gate entry, but treat it as noise
    until the cold gate says otherwise.
  - C6 ms is the step-timing forward ms when the engine exports cumulative step-timing counters in `/metrics`
    (`step_timing` block), else the C6 step ms from client spans.
  - The step-timing log lines cover 256 multi-session steps and carry partial windows across arm boundaries (one line
    per C6 phase in r73), so a log-sourced forward ms mixes two arms and is shown but not used for verdicts.
- **Faults**:
  - An Xid change, a fatal log line, the hang watchdog or a dead container stops the session (`FAULT`). Then:
    - host stacks are saved (`hang/hang_stacks.sh stacks` -> `fault.*`) and the log is saved;
    - cores move from the prefix tier to `cores/`, and the container is stopped;
    - the exit trap restores production (the restore rule under [Configuration](#configuration): whenever
      production is down on the production host; `RESTORE=always` forces it, `NO_RESTORE=1` skips).
  - A flag that cannot be applied or verified (400, 409 after retries, mismatching `GET`) stops the session too
    (`ARM-ERROR`).
  - A process-wide fallback in the log (`hop fusion: disabled for the process`, `... disabled for this process`) is a
    `FAULT` as well: every later arm, controls included, would run the fallback.
  - Exit codes: 0 done, 2 refused / boot failed, 3 `FAULT` (also: engine unreachable), 4 `ARM-ERROR`, 5 `CRASH`
    (harness exception, traceback in `CRASH`), 130 interrupted.
  - The exit trap restores production in all of them and ignores a second Ctrl-C while it does; `RESTORE-FAILED` +
    a stderr line when production is not running afterwards.
- **Safety**:
  - Refuses to start while production is up unless `STOP_PRODUCTION=1`, while another harness engine runs, while
    another process uses the `WW_GPUS` cards (checked again after production is stopped), or while another GPU job
    holds `WW_GPU_LOCK` ([GPU job lock](#gpu-job-lock); a caller's inherited lock counts as held).
  - No `pkill`; runs under `env -u SHELLOPTS`.
  - The API key is read from `WW_ENV_FILE` at run time and only ever appears in output as `$API_KEY`.
- **Cold identity gate with the needle** (r79):
  - `results/agents/r79-20261208/arm.sh` kind `abxn` = the r77 cold `abx` arm (prime, C6 404k x2, C1 x2, 25k x2)
    plus `needle_hash.py` on the same boot (fresh prefix tier, so the needle prompts are computed cold).
  - Its `check.py` fails an arm whose `<label>-nhash.jsonl` differs from the r68c needle hashes (besides prime / A1 /
    25k).
  - Use it for every cold bracket that touches the prompt path or a boot-time setting.
  - That `arm.sh` is a historical copy: it hard-codes its own output directory in the legacy-prefix `BENCH_OUT`
    variable and its env check greps for the legacy prefix only, so on a `WW_*` image `<label>.env` comes out empty.
  - On current images use `warm_bracket.py` with the `needle` phase and a cold prime
    (`plan --phases c6,c1,25k,needle ...`, `run --prime cold`, as in the 2026-12-09
    [validation](../reports/ww-env-validation-20261209.md)), or copy `arm.sh` through `tools/env_rename.py` first.
- **Cold nsys gate** (`gate_cmds.sh`, written by the report, never run automatically):
  - Tracing needs a profiled boot per arm, so the winners (and `GATE:` arms) get the r75 gate flow: `GC`,
    `G<arm>`..., `GCC` through copies of `r75-20261207/{session,arm,watchdog}.sh`, `check.py`, `nsys-light.yml` in
    `agents/<session>-gate/`, then `analyze_gate.sh` / `cmp_gate.sh`.
  - Arms that unset a flag (`FLAG=`) are left out with a note: `arm.sh` exports `FLAG=` and `override.yml` reads
    `${FLAG:-default}`, so the cold boot would get the production value (the same holds for `BOOT_ENV`); give such
    arms an explicit off value.

### Warm prime (`PRIME=warm`, default) vs `PRIME=cold`

The engine's prefix tier (`WW_PREFIX_DIR=/prefix`, bind-mounted from `WW_HOST_PREFIX_DIR`; `WW_PREFIX_RAM_MIB`
6 GiB, `WW_PREFIX_DISK_MIB` 64 GiB) stores content-addressed KV snapshots (`<sha256>.kv`) at prefill boundaries
and restores them for an identical token prefix, across boots.

- The other drivers empty `prefix-scratch/` before every boot on purpose (independent arms).
- `PRIME=warm` instead mounts a persistent tier, `$PREFIX_ROOT/<image id>` (`~/.cache/white-whale-bracket/...`;
  `PREFIX_SCOPE=shared` or `PREFIX_DIR=` to choose).
  - The second and later sessions on the same image then restore the six 404k prime prompts, the six coding prompts
    and the 25k edits instead of recomputing them (~7 min of cold prefill per boot).
- The first session on an image primes cold and fills it.
- The live-swap subdirectory (`live/`), stale core pipes and cores are cleared before boot.
- Prime wall time, `prefix_reused_tokens` and `restored` are recorded either way.

Caveats:

- The snapshot key covers the prefill flags, chunk size, tokenizer, config and checkpoint files, but **not the
  engine binary**: a stored snapshot from another image is restored as-is. Hence the per-image default, keyed by the
  image **ID** (`docker image inspect --format {{.Id}}`, first 16 hex digits), not the tag: a rebuilt image under the
  same tag gets a new, empty tier.
- **Hard rule:** `PREFIX_SCOPE=shared` or `PREFIX_DIR=` only when the prefill path (prompt kernels, chunking, TP2
  prefill staging, prefill flags) is identical between the images that share the tier; otherwise `PRIME=cold`
  (fresh, emptied tier) so the prefill under test computes the prompts.
- The disk tier evicts oldest-written files above 64 GiB per tier (checked at boot and on store), but nothing caps
  the sum over tiers (one full session writes ~25 GB per image). The script keeps the `PREFIX_KEEP` (3) most
  recently used `<16-hex>` tiers under `PREFIX_ROOT` and deletes the older ones (logged in `runner.log`).
- After the prime, every phase restores its prompts (RAM tier / page cache) in every arm; measured waves were
  already restored in cold-boot arms, but the warm-up waves now are too.

### What carries across arms

The arms share one process, so anything stateful carries over:

- the expert cache (fills per arm and phase are reported, compare them before reading a C6 delta);
- the prefix RAM tier and page cache (the same for every arm after the prime);
- CUDA allocator state;
- process-wide fallbacks (a fault; [warm bracket mode](#warm-bracket-mode-warm_bracketsh)).

Drafter and prompt-lookup state (`WW_ADAPTIVE_LOOKUP`, learned drafter) is per request and does not carry.
Interleaved controls are the guard for the rest: compare an arm with its two neighbouring controls, never with a
control from the other end of the session.

### When warm mode is valid

Valid for **dispatch-only** flags: settings read per step or per launch that select

- kernels;
- launch shapes;
- stream use for already-allocated resources;
- drafter or verification widths;
- host bookkeeping;
- host policies read per draft call, per prompt layer or at admission (the confidence policy, the lookup knobs,
  head-parallel prompt attention, the shared-prefix window; since 2026-12-11).

Requires a **cold boot** (`arm.sh`-style sessions, one boot per arm, fresh prefix tier):

- boot-time allocation: arena / pool / cache sizes (`WW_DECODE_ARENA_MIB`, `WW_MOE_CACHE_GIB`,
  `WW_TRANSIENT_POOL_MIB`, headroom), expert placement, page policies, anything sized before `serving`;
- prefill-path changes (prompt kernels, chunking, TP2 prefill staging): they also change what the prefix tier
  stores, and with a warm tier the prompts are not recomputed at all;
- structural stream / landing setup: hop-fusion channel sets and landings, peer rings, copy streams, CUDA-graph
  capture, anything created once at boot or warm-up;
- the warm-up path itself (`WW_WARMUP*`), poison / debug-sync / NVTX / nsys profiling (needs a profiled boot);
- final promotion evidence and the vLLM comparison: confirm a warm winner with a cold `abx` bracket (or the cold
  gate) on a fresh boot, as production starts cold.

The endpoint itself refuses non-switchable flags (400), so warm mode cannot silently apply a boot-time setting.
Interleaved controls also absorb state drift across the session (fragmentation, live sessions, page cache); a
control spread above the usual ±8 % C6 noise means the session is not usable for close calls.

### Runtime arm vs boot arm

Rule (binding since 2026-12-11): **if a flag is runtime-switchable, its arm is a runtime arm** on one primed engine
(~3 min per arm); a cold boot per arm (~10–45 min) is only for flags that are boot-only.

- Engine flags are added runtime-switchable by default (`CONTRIBUTING.md`, "Runtime flags").
- The list is `GET /admin/flags` `switchable` (CONFIGURATION.md, "Runtime flags endpoint").
- The boot-only ones and why: [runtime flags 2026-12-11](../../docs/notes/runtime-flags-2026-12-11.md).

- **Runtime arm** = a set of flag flips: `NAME:FLAG=VAL[,FLAG=VAL]` in a `warm_bracket.sh` arm list.
  - The flags are reset to the boot values, then set, then the effective values are verified.
  - On an engine held with `HOLD=1`, the same arm by hand:
    `python3 -I benchmarks/harness/warm_bracket.py flip 'NAME:FLAG=VAL'` (`flip C` resets).
  - Values may contain `:` and `+` (`WW_CONFIDENCE_POLICY=fixed:0.4+survival:0.2/cap:5`); a `,` inside a value
    continues it.
- **When a flip takes effect** (CONFIGURATION.md, "Runtime flags endpoint"): kernel and gate flags at the next step;
  the lookup knobs and `WW_THINK_STYLE` at the next admitted request; `WW_IDLE_TOOL_PREFILL_MAX_TOKENS` at the next
  finished turn; *idle only* flags (`WW_PREFIX_SHARE`, `WW_CONFIDENCE_TRACE`) after the drain the harness already
  does (a 409 is retried after another drain).
- **Shortest identity fixture for narrow levers.** A slope-only or solo-only arm (a solo gate cap, a solo policy
  side, a thinking-only setting) runs only `plan1`: ONE planning task of the app fixture.
  - `plan1` is C1 and greedy. Its hash is the identity check against the session's `prime-plan1` pass; a difference
    invalidates the arm.
  - Scope the arm and its controls with `@`: `PHASES=plan1 ... C S3@plan1:WW_CONFIDENCE_POLICY_SOLO=cap:3 S5@plan1:...=cap:5 C@plan1`.
- **Skip guards the lever cannot touch.** Run a guard only where the lever's code path runs.
  - A solo cap or a solo policy side cannot change C6, 25k or the prime (they never verify a single session alone),
    so do not run `c6` / `25k` for it.
  - Guards by lever: `c6` / `25k` for anything multi-session, `needle` for prompt-path flags, `app` for the full
    fixture.
  - The plan warns when a scoped arm's controls do not run its phases (those metrics then get no verdict).
- **Boot arm** only for boot-only flags (sizes, namespaces, captured graphs, streams; the list above) and for the
  final promotion check (production boots cold). Identity of a runtime flip with a boot at the same value is checked
  once per flag on the GPU (the note's "GPU identity checks"), not per bracket.

### Measured (r77, 2026-12-07)

Validation against a cold `abx` arm of the same image (`reports/r77-warm-kernels-20261207.md` §3):

- Warm controls agree with each other to 0.00 ms (C1) / 0.06 ms (C6 `forward_ms`), and with the cold arm on C1
  (+0.03 ms) and 25k.
- The known lever `WW_FAST_ATTN_V2=0` reproduces r75's cold delta (C6 +2.78 / C1 +0.81 ms against +3.15 / +0.84).
- The warm C6 level is ~0.5 ms (1.3 %) below the cold arm's like-for-like value (the cold C6 phase contains the cold
  prefill of the coding prompts: 10.4k against ~7.2k fills), so compare warm arms only with their neighbouring warm
  controls.
- Times: a warm arm 94–99 s with `pre,c6,c1,25k` (46 s with `c6,c1`), a cold arm 9.8 min; the first session on an
  image primes cold (479 s), later ones restore the tier (40–64 s; the six 404k prompts in ~10 s).
- The first control of a session shows ~5 % more C6 fills, and sweeping many tile shapes grows persistent scratch
  (VRAM floor −55 MiB per new `WW_STABLE_DOT_WS_R/_TB` pair, not released by `reset`).
- The verdict uses `forward_ms`: a lever whose gain is in `draft_ms` (`WW_HEAD_TOKEN_TILES=8`, the drafter head)
  shows as "mixed"; read the per-arm draft / finish columns in `arms.jsonl` as well.

### Expected session time

A session is one boot + one prime + per arm the measured phases:

| Part | Time |
|---|---|
| One boot | ~1.5 min |
| One prime, cold | ~8–9 min = 404k prime 3.5 + coding warm-up 4 + 25k 1 |
| One prime, warm tier | a few seconds per 404k prompt to restore; measured 40–64 s ([Measured](#measured-r77-2026-12-07)) |
| Per arm, the measured phases | C6 3 waves ~35 s, C1 3 waves ~10 s, 25k 2 waves ~45 s, flip/drain/snapshots ~15 s: ~2 min by the r73/r75 timings; budget up to ~7 min per arm with longer `PHASES` or slow drains |

`C/X1/X2/C/X3/X4/C` = 7 arms: ~25 min with a cold prime, ~17 min warm, against ~70 min for the same bracket with
cold boots. `--dry-run` prints the estimate for a given plan.

### Testing the harness without a GPU

`--mock` runs the whole arm loop against `mock_engine.py` (the endpoint spec plus `/mock/run`, which returns the
JSONL records the real tools print and writes step-timing lines with the engine's 256-step carry-over).

- Mock flags: `WW_MOCK_SPEED` (step-time multiplier), `WW_MOCK_BREAK_HASH=1`, `WW_MOCK_FAULT=1`.
- `MOCK_ARGS="--conflict-once --step-timing-metrics --reset-step-timing"` exercise 409 handling and the `/metrics`
  step-timing source.
- Unit tests: `python3 -m unittest tests.test_warm_bracket`; the timed-window protocol and the build wrapper:
  `python3 -m unittest tests.test_harness_measuring` (stub docker, a shell loop as the build).

### App phase (app-building agent fixture)

`tools/app_build.py` drives deterministic app-building agent sessions on the OpenAI chat route.

| Task set | Tasks |
|---|---|
| default | five sessions: a Vite + Three.js product configurator, a FastAPI + SQLite todo API with tests, a Rust CLI with clap + serde, a Next.js dashboard page with charts and a pandas data pipeline |
| `--tasks planning` | four design-reasoning tasks instead: their turns ask for architecture and trade-off reasoning before any code, the live planning regime ([session B2](../reports/app-planning-20261210.md)) |

- **Sampling:** `--temperature` (default 0) samples; only T = 0 hashes are an identity gate.
- **Turns:** each is a 3–4 turn conversation with three function tools (`write_file`, `read_file`, `run`): the model
  plans (thinking on) and writes files.
- **Tools:** the driver answers every tool call with a canned result (file written, canned install/build/test output)
  after a tool delay, so the transcript grows like a real agent session.
- **Reruns:** greedy (temperature 0); history is replayed with the driver's own tool-call ids, so reruns send
  byte-identical prompts.
- **Why:** the headline C1/C6 fixtures decode code, while agent sessions spend much of their decode on planning and
  thinking text ([BENCHMARKS.md, throughput by content class](../../BENCHMARKS.md#throughput-by-content-class)).

Since v2 (2026-12-09) the defaults reproduce the regime of a real session (~50k context, thinking on, long planning
phases at ~130 tok/s): the v1 fixture sent prompts well below 50k, capped requests at 1,024 tokens and 2 per turn, and
answered tools instantly, so idle tool prefill never ran.

| Option | `app` (v2 default) | `app-short` (v1, regression guard) | Why |
|---|---|---|---|
| `--history N` | 40000 | 0 | Frozen agent history before each session's first task (generated by `tools/app_history.py`, described after this table); prompts start at ~45k |
| `--max-tokens` | 8192 | 1024 | Thinking phases are long; 1,024 cut most planning requests (`length_stops`) |
| `--requests-per-turn` | 4 | 2 | Tool round trips per user turn |
| `--tool-delay` (s) | 0.5 | 0 | Sleep before each canned tool result; > 0.2 s lets idle tool prefill start (`src/model.rs` `idle_tool_delay`) |
| `--effort` | not sent (engine 75) | not sent | `reasoning_effort`: `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, `ultra` or 1–100 ([API.md](../../API.md#thinking-and-effort)) |
| `--thinking` | on | on | Sent as `thinking.type` `enabled` / `disabled` |
| `--clients` | 1 | 1 | 2–6: concurrent sessions, each runs every task (order rotated per client, own project names and history seed) |
| `--solo-client K` | unset | unset | With `--clients 1`: client K's workload of a `--clients K+1` run (its rotation, project variant and history seed) alone, the solo reference for that client's hashes |

The history (`tools/app_history.py`) is generated, not committed.

- **Determinism:** seeded `random.Random`, stdlib only, so the same (N, seed) gives the same bytes on every host
  (default 40k: 98 messages, 152 KB, 39,871 real tokens; sha256 pinned in the tests).
- **Content:** earlier work of the same family: eight small projects (Python, TypeScript, Rust) with user requests,
  planning in `reasoning_content`, `write_file` calls with complete source files, `run` calls and canned results, and
  short answers.
- **Sizing:** per-kind characters-per-token ratios calibrated against the checkpoint tokenizer; the real count lands
  within ±2 % of N (tests; measured −1.1 % to +0.6 % at 5k–80k).
- **Reuse:** a session's tasks share its history, so from the second task on the system + history prefix is restored.
- **Idle tool prefill:** only runs for prompt + output up to `WW_IDLE_TOOL_PREFILL_MAX_TOKENS` (default 32,768): with
  the 40k history it cannot fire unless the engine is booted with a larger cap (the tool prints a note; pass
  `--idle-cap` to match).

Recorded per request (`rows`), per turn (`turns_summary`), per task (`segments`) and per session (summary):

| Field | Meaning |
|---|---|
| `ttft_s`, `ttfv_s` | Time to the first output token, to the first non-thinking token (content or tool call) |
| `prompt_tokens`, `restored` | Prompt tokens; restored prefix (`cached_tokens`, else `prompt_cache_hit_tokens` / `cache_read_input_tokens`) |
| `prefix_line` | The engine's `prefix tier=ram\|disk tokens=N` line in the request's admission window (C1, with a log) |
| `grid`, `pow2_point`, `last_compute`, `predicted_restore` | `prompt_tokens // 12288`; the largest chunk × 2^k checkpoint; the last full chunk; the point the engine should restore at from the session's earlier prompts (Python copy of `src/model.rs` `checkpoints()`, no eviction) |
| `predicted_restore_grid`, `grid_line`, `prefix_grid` | The same prediction with `WW_PREFIX_GRID=1` restore candidates (`src/model.rs` `restore_points()`); on a grid boot the engine's `prefix grid restore=<kind> tokens= prompt= rows_saved=` line and the request's `/metrics` `prefix_grid` delta |
| `sha256` (per request) | The request's own output hash (reasoning, content, tool calls): per-request identity across boots |
| `thinking_tokens`, `visible_tokens`, `thinking_tok_s`, `visible_tok_s` | Output split at the last reasoning delta (reasoning tokens include `</think>`) |
| `prefill_steps`, `thinking_steps`, `visible_steps` | C1: batch steps per segment from `/metrics` samples before, at the first visible delta and after the request; prompt steps (chunk and checkpoint splits from the restored point) are taken out of the thinking segment |
| `tool_s`, `idle_eligible`, `idle_prefill_tokens` | Tool delay after the request; whether idle prefill could start (tool call, delay > 0.2 s, prompt + output ≤ cap, ≥ 512 output tokens); `/metrics idle_tool_prefill_tokens` gained before the next request |
| `prefill_share`, `decode_share`, `tool_share` (+ `other_s`) | Of wall time = request walls + tool delays; prefill = to the first token (includes queueing at C > 1), decode = first to last token |
| `thinking_share`, `*_tokens_per_step`, `*_accepted_per_step` | Thinking share of output tokens; output tokens per batch step per segment, accepted ≈ tokens per step − 1 (an approximation: the boundary sample lands a few steps late); with `WW_SPEC_PROBE=1` also `*_drafted_accepted_per_step` |
| `clients_summary`, `aggregate_tok_s` | `--clients` > 1: per client tasks, tokens, wall, stream decode tok/s; the aggregate is session output tokens / wall (= `wall_tok_s`), not a sum of the client rates |
| `regime` | `first-pass` (restores within `predicted_restore`: real-session prefill and TTFT) or `repeat` (some request restored more than this process stored: a byte-identical rerun or a warm tier; prefill share and TTFT are then not the real-session regime); also printed on stderr |
| `log_error`, `errors` | The log command's failure (non-zero exit, missing file: never parsed as a log); per-client failures (an HTTP 429, a dropped stream: that client stops, the others go on, exit 1) |

Output order:

1. each task record is written as soon as the task finishes (a later failure keeps it);
2. then one `"log": true` record with the log-derived per-task fields (`spec`, accepted / proposed per step,
   `prefix_lines` per request; `app_build.fold_log` merges them back);
3. then the summary.

`--require-probe` exits 2 with "engine has no spec_probe counters" before sending anything when `/metrics` lacks the
probe block (an image without the probe ignores `WW_SPEC_PROBE=1` silently).

Per task also (unchanged from v1):

- wall time, output tokens, decode tok/s, thinking share;
- `/metrics` deltas (`batch_steps`, `requests_started`, `prefix_reused_tokens`, `idle_tool_prefill_tokens`);
- output tokens per batch step;
- accepted and proposed drafts per drafted step from the engine's per-request `speculative source=… rounds proposed
  accepted` log lines (when a log is given);
- the sha256 of the task's generated text (reasoning, content, tool names and arguments) for the identity gate.

```bash
# standalone, C1 (production or a harness engine; the key and URL resolve as for the other tools)
python3 tools/app_build.py --log-cmd 'docker logs -t --since {since} white-whale-bench' > app.jsonl
python3 tools/app_build.py --tasks fastapi-todo,rust-cli,pandas-pipeline --effort low      # 3 tasks, effort low
python3 tools/app_build.py --history 0 --max-tokens 1024 --requests-per-turn 2 --tool-delay 0   # = app-short
python3 tools/app_build.py --clients 3          # three concurrent sessions
python3 tools/app_build.py --solo-client 2      # client 2 of a --clients 3 run, alone (its solo greedy reference)
python3 tools/app_build.py --tasks planning --temperature 1   # the planning set (design reasoning), sampled
python3 tools/app_history.py --tokens 40000 --count   # history size (real count under uv --with tokenizers)

# warm bracket: the `app` / `app-short` phases (prime adds prime-app / prime-app-short, the session's references)
PHASES=c1,25k,app WW_IMAGE=... STOP_PRODUCTION=1 env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh C X1:... C
```

- **Multi-client greedy references need `WW_HEAD_PARALLEL_MIXED=1`** (production since 2026-12-11).
  - With it every client of a fresh `--clients N` run writes its solo text (1017 pack: planning C3 `6f0b8546ab3a` =
    C1 `2bb91304ddcd` for client 0, `--solo-client 1` `0be79b2cd3c5`, `--solo-client 2` `0869ebd52269`, 12/12 task
    hashes; not re-recorded on the 1214 pack).
  - Without it a prompt chunk that runs beside a decoder takes the gathered attention path, which is not
    bit-identical, so the text depends on timing (fresh C3 `8fc8cd67219c`); references made that way (session F's
    C2/C3) are only valid with the flag off.
  - A C3 run after C1/C2 on the same boot restores most prompts and is a different (repeat) regime either way
    ([head-parallel mixed](../reports/head-parallel-mixed-20261211.md), [identity](../reports/identity-concurrency-20261211.md)).
- In a bracket the `app` phase's verdict metric is app decode tok/s (`app_tok_s`).
  - The report adds the columns `app t/s`, `app a/st` (accepted per drafted step), `think%` and `app ref` (hash
    identity against the session's own prime-app pass: `session ok`).
  - An app hash difference fails the app phase only: its tok/s leaves the verdict and the verdict notes it. The arm's
    c1 / c6 / 25k / needle verdicts stay valid.
  - `app-short` is identity-checked against its own prime pass and reported as `app_short_tok_s` (no verdict).
- The fixture has no frozen reference hashes yet: identity is checked within a session. Freeze them (as `A1` and
  `NEEDLE_REF`) after the first GPU session. v2 hashes differ from v1 (the prompts changed); `app-short` keeps v1's.
- Budget: ~810 s per `app` pass, ~120 s per `app-short` pass (estimates, not measurements). `--transcripts DIR` saves
  the full conversations for CPU replays (lookup screens).
- Plans built on it: [app baseline session](plans/app-baseline-session.md), [lookup A/B](plans/app-lookup-ab.md),
  [low-confidence tree speculation](../../docs/notes/tree-speculation-lowconf-2026-12-09.md).
- With an engine booted with `WW_SPEC_PROBE=1` (boot-only: `BOOT_ENV="WW_SPEC_PROBE=1"`), each C1 task record and the
  summary also carry the `/metrics` `spec_probe` deltas and their rates (p, q, gated share of solo steps and of decode
  time, modelled tree (2) phase gain), and the report adds a `spec probe <arm>` block
  ([how to measure p and q](../../docs/notes/tree-speculation-lowconf-2026-12-09.md#7-how-to-measure-p-and-q-ww_spec_probe1)).
- With `WW_TREE_LOWCONF` on (runtime-switchable, so a warm arm: `T21:WW_TREE_LOWCONF=1`), each C1 task record and
  the summary carry the `/metrics` `spec_tree` deltas and their rates (fired share of gated solo rounds, root hit on
  candidate 1 / 2 / later, child hits, extra tokens and rows per tree round), and the report adds a `spec tree <arm>`
  block ([bracket plan](plans/tree-lowconf-bracket.md)).
- Unit tests (fake OpenAI server in-process, mock bracket session, history determinism, grid rule):
  `python3 -m unittest tests.test_app_build` (the real-token ±2 % check runs under
  `uv run --with tokenizers==0.22.2`).

### Prefix-grid bracket (`prefix_grid.sh`)

`WW_PREFIX_GRID` is boot-only, so its bracket ([plan](plans/prefix-grid-bracket.md),
[note](../../docs/notes/prefix-grid-2026-12-09.md)) is a sequence of cold boots, each with a fresh, empty private
prefix tier (`server_up`), driven unattended by `prefix_grid.sh`:

- Arms L1 G1 G2 L2 (`WW_PREFIX_GRID=0/1`), each one first pass of `tools/app_build.py` (v2 defaults, all five tasks,
  C1, greedy) with transcripts and the engine log; `IDLE=1` (default) adds I1 (grid +
  `WW_IDLE_TOOL_PREFILL_MAX_TOKENS=131072`), `SHORT=1` the same-block pair S0/S1 (`--tool-results short`, idle cap 0 /
  131072).
- Cold identity: one fresh boot per cold request.
  - `prefix_grid.py select` picks `COLD_TURNS` (3) crossing requests from G1: predicted grid restore beyond the
    legacy one, confirmed `restore=grid` first, one per task first.
  - Each is re-sent verbatim from G1's transcript as the first request of its own fresh boot K1..K3 (nothing stored
    yet, `restored` must be 0).
  - The boots alternate grid / legacy (`COLD_MODES=alternate|grid|legacy|both`).
  - Why one boot each: there is no endpoint that empties the tier, and on one boot every later request would restore
    the shared 40k history.
- Guard: `warm_bracket.sh C` with `PRIME=cold PHASES=c1,25k` on a grid boot (`GUARD=both` adds a legacy boot and the
  ±8 % tok/s check).
- `prefix_grid.py report` writes `report.md` / `summary.json` with:
  - a per-request table: prompt, predicted and measured legacy and grid restore, rows saved,
    [TTFT](../../docs/glossary.md#ttft) L vs G, Δ;
  - totals per arm: Σ TTFT, mean TTFT of crossing and other requests, `/metrics` `prefix_grid` deltas;
  - the identity tables, guards, and boots (Xid before/after, boot and app seconds).
- The report's verdict is one of:
  - `stop`: Xid or fatal line; the driver stops at once;
  - `reject`: any per-request hash difference across the arms, or a cold re-send differing;
  - `incomplete`;
  - `promote`: crossing TTFT lower on both G samples than on both L samples, other requests within +8 %, guards ok;
  - `no-gain`.

```bash
WW_IMAGE=white-whale:<sha> STOP_PRODUCTION=1 env -u SHELLOPTS bash benchmarks/harness/prefix_grid.sh
env -u SHELLOPTS bash benchmarks/harness/prefix_grid.sh --dry-run      # arms, commands, estimate (~102 min default)
python3 -I benchmarks/harness/prefix_grid.py report --out <session dir>  # re-render the report
```

Unit tests: `python3 -m unittest tests.test_prefix_grid`.

### Shared-prefix bracket (`prefix_share.sh`)

`WW_PREFIX_SHARE` is boot-only too ([plan](plans/shared-prefix-bracket.md),
[note](../../docs/notes/shared-prefix-dedup-2026-12-10.md), first run: [session G](../reports/session-g-20261211.md)).
`prefix_share.sh` drives it unattended: one cold boot with a fresh tier per arm, and a 64-token warm-up request after
`serving` on every arm.

- **Fixture arms `ARMS="L1 S1 S2 L2"`** (`WW_PREFIX_SHARE=0/1`): `tools/edit_scaling.py --clients 6 --waves 2 --vary 7`,
  then `--clients 1`. `/metrics` is saved before and after each run, and `share.log` keeps the `prefix share` /
  `prefix tier=` lines. An S boot must log `prefix share: on` with `prefix_share.active` true; an L boot must report it
  false. Otherwise the arm fails its precondition.
- **App arms `APP_ARMS="AS AL"`:** `tools/app_build.py --clients 3` (greedy, distinct projects: share must not
  trigger), then the planning set C3 at T = 1 with `--seed-base 1000` (`PLANNING=0` skips it).
- **Guard `GUARD=1`:** `warm_bracket.sh C` with `PRIME=cold PHASES=c6,c1,25k,needle` (`GUARD_PHASES`) on an S boot,
  `HOLD=1`. While it is held, `SHARED404=1` sends one `six_streams.py --shared` fan-out (`SHARED_SEED`) for the RAM
  and churn counters.
- **Arm lists:** `ARMS=` / `APP_ARMS=` (empty) skip that group.
- **Stops and exit:** an Xid change or a fatal line stops the session. Production is restored at exit, and the
  scratch tiers are deleted.

```bash
WW_IMAGE=white-whale:<sha> STOP_PRODUCTION=1 env -u SHELLOPTS bash benchmarks/harness/prefix_share.sh
env -u SHELLOPTS bash benchmarks/harness/prefix_share.sh --dry-run
python3 benchmarks/harness/prefix_share_report.py --out <session dir>   # first tokens, hashes vs L1, counters, app
```

### Verify-row cost bracket (`verify_rows.sh`)

The confidence policy (`WW_CONFIDENCE_POLICY[_SOLO]`) is boot-only, so `verify_rows.sh` boots each arm cold
([plan](plans/verify-row-cost-bracket.md), first run: [session H](../reports/session-h-20261211.md)). Every arm boots
with `WW_STEP_TIMING=1` and gets a 64-token warm-up request.

- **Arm syntax:** `ARMS="NAME=SPEC@MODE ..."`. `SPEC` is `prod` (no solo override) or a policy side passed as
  `WW_CONFIDENCE_POLICY_SOLO`. The boot's `confidence policy:` line must show that solo side, or the arm stops.
- **Mode `g`:** greedy planning C1. The hash must start with `GREEDY_REF` (default `61da3309f2d4`, the 1214 pack), or the session
  stops. A 5 s `/metrics` poller records the `step_time_ms` ring, including `forward_ms_p50`.
- **Mode `f`:** mode `g`, then planning C1 T = 1 with seed bases 1000 and 20261210, the default set C1 T = 1 with
  seed 20261210, and planning C3 T = 1 with seed 1000. `SKIP_DEFAULT=1` and `SKIP_C3=1` drop those runs.
- **Mode `n`:** nsys boot (`nsys.yml`, `WW_NVTX=1`). The driver captures `NSYS_DUR` seconds once greedy planning has
  produced `NSYS_AFTER_TOKENS` tokens, then runs `analysis/nsys_families.py`. Never use it for speed numbers.
  `NSYS_APP_ARGS` is appended to that `app_build.py` command: `NSYS_APP_ARGS="--temperature 1 --seed-base 1000"`
  captures a T = 1 step ([planning-gap round](plans/planning-gap-round.md)).
- **Stops and exit:** an Xid change or a fatal line stops the session. Production is restored at exit.

```bash
WW_IMAGE=white-whale:<sha> STOP_PRODUCTION=1 ARMS="P=prod@f K5=cap:5@f K2=cap:2@g" \
  env -u SHELLOPTS bash benchmarks/harness/verify_rows.sh
python3 benchmarks/harness/verify_rows_report.py <session dir>...   # arm table + step / forward fit on rows per step
```

**Caveat (review 2026-12-11):** `WW_HEAD_PARALLEL_PREFILL` / `WW_HEAD_PARALLEL_MIXED` change computed values, not just a code path (the split and gathered prompt-attention paths are not bit-identical).

- A runtime flip changes greedy hashes in phases where prompts run beside decoding (c6, 25k).
- The prefix snapshots written during such an arm leak into the controls that follow.
- Run those arms last, compare them on TTFT, and wipe the private tier before the next control ([review](../../docs/notes/runtime-flags-2026-12-11-review.md)).

### Turn-TTFT bracket (`turn_ttft.sh`)

`WW_PREFIX_TURN_STEPS` ([plan](plans/turn-ttft-bracket.md), [note](../../docs/notes/turn-ttft-sub-grid-2026-12-11.md)).
The session runs one step per invocation, so every command stays under 10 min and runs under `nohup`.
`WW_BENCH_OUT` names the session directory and is required.

- **Boot:** `STEP=boot ARM=<arm>` releases any held boot. It then starts `warm_bracket.sh HOLD=1 PRIME=none` in the
  background:
  - a cold boot with a fresh private tier, no prime and no arms;
  - boot env: production, the identity pins, `WW_STEP_TIMING=1 WW_TIMING_RESTORES=1 WW_PREFILL_TIMING=1`, then the
    arm's settings;
  - the engine stays held under the GPU lock and the watchdog;
  - `RESTORE_IF_EXPIRED=1`: an abandoned hold restores production when `HOLD_MAX_S` (3600 s) expires.
- **Arms:** `L` (flag off), `B` (gap 1024), `B5` (gap 512), `I`, `K`, `KL`, `Lg`; own-output reuse
  ([round 2 plan, phase 2](plans/turn-ttft-round2.md#4-phase-2-separate-session-after-the-02-build)): `W` / `KW`
  (production's schedule), `E` / `KE` (`WW_IDLE_OWN_OUTPUT=1`), `Es` (`=solo`), `O` (`WW_PREFIX_OWN_OUTPUT_KV=1`).
- **Client steps** (`g1 g2 t1a … def2b`; `c3t1a`/`c3t1b`/`c3t2a`/`c3t2b` = H1/H2 at C3 and T = 1 with seed bases
  20261210/1000) run `tools/app_build.py` against the held engine. `RUN=<label>` names a step's files, so the
  same step can run once per runtime arm on one held boot ([C3 runtime bracket](plans/c3-runtime-bracket.md)).
  Each step keeps:
  - the run JSONL and transcripts;
  - `/metrics` before and after;
  - its engine log (`.engine.log.gz`);
  - `analysis/prefill_timing.py --min-rows 128` output.

  An Xid change or a fatal line writes `FAULT`, releases the boot and restores production. `SET=WW_X=v` flips runtime
  flags on the idle engine first (e.g. B5 on a B boot).
- **Request classes** (`turn_ttft.py classes RUN.jsonl…`):
  - classes: `first`, `tool` (+tool result), `user` (+user turn), `repeat` (restored to its last block);
  - per request: prompt, restored and computed rows, TTFT, `prepare_ms` (`/metrics` `requests[]`, written by
    `app_build.py` with `class` and `prev_finish`), engine prefill seconds, restore kind (`restore=turn` included) and
    clips;
  - per-class table and the prefill fit.

  On the think-style-verify data it reproduces the note: 125 requests, mean TTFT 1.033 s, mean tail 7,518 rows, fit
  0.316 s + 0.0966 ms/row.
- **Picks** (`STEP=select`, i.e. `prefix_grid.py select --kind turn`): one `restore=turn` request each for +tool,
  +user, crossing and fallback, from B's g1/g2, plus `manyclip`.
  - `manyclip` is the request with the most estimated cold clips (review finding 4): the earlier requests'
    `last_prefix` blocks in the last chunk, ≥ the gap apart.
  - On the planning fixture it has 1 clip. The worst case comes from `quality_multiturn.py --vary-exemplars
    --conc 1` (7 clips per prompt).
- **Cold re-sends** (`STEP=cold ARM=K|KL PICK=i`) re-send a pick as the first request of its own fresh boot, and
  `restored` must be 0. The engine has no request flag that bypasses the tier. The picks share the ~38k history, so
  each pick needs its own boot.
- **Gate 2c compares decode steps:** batch steps minus the request's `prefill-timing` step lines. A cold re-send
  runs more prompt steps than the restored source, so raw `batch_steps` differ by design.
- **Seeded re-sends** (`STEP=seed ARM=B|K`) send a pick at T = 1 with a fixed seed. On B the previous request goes
  first with `max_tokens` 1, so the pick restores at its clip; on K the pick runs cold.
- **Paired chain re-send** (`STEP=pair HALF=a|b` on fresh `L-pair` / `B-pair` boots): `turn_ttft.py chain` replays
  B's `t1a` / `t1b` in recorded order, open loop.
  - It sends the exact recorded messages with the same seeds, temperature, `max_tokens` and think style, and waits
    the recorded tool delays.
  - `TSET=t2` re-sends the seed-1000 runs (`pair2-*`).
  - `MIN_GAP=S` waits at least S s before every request but the first (`pair-*-gapS`: a user slower than the fixture).
- **Own-output picks** (`STEP=select KIND=own-exact`, `turn_ttft.py select --kind own-exact` on E's g1/g2): requests
  restored at an end clip (`restore=own-output-exact`); `STEP=cold ARM=KE|KW PICK=i KIND=own-exact` re-sends them
  cold. `turn_ttft.py classes` counts `own-output-exact` and `own-output-kv` restores per class.
- **Guards** (`STEP=guard ARM=B|L PHASE=prime|c1|c6|25k`) run `warm_bracket.sh C`; `prime` is a cold prime with the
  needle check.
- **Report** (`turn_ttft_report.py`, also run by `STEP=end`, which restores production and runs the LiteLLM smoke):
  - per-class tables per boot, step, arm and seed base;
  - the paired B − L;
  - gates 1-6, including the flag-off check `turn_ttft.py` `GREEDY_REF` (`61da3309f2d4` on the 1214 pack);
  - the co-criteria and the kill rule;
  - verdict: `stop`, `incomplete`, `reject` or `promote candidate`.

```bash
export WW_IMAGE=white-whale:<sha> WW_BENCH_OUT=benchmarks/results/agents/turn-ttft-<date> STOP_PRODUCTION=1
nohup env -u SHELLOPTS bash benchmarks/harness/turn_ttft.sh STEP=boot ARM=L > $WW_BENCH_OUT/L-boot.log 2>&1 &
nohup env -u SHELLOPTS bash benchmarks/harness/turn_ttft.sh STEP=g1 ARM=L > $WW_BENCH_OUT/L-g1.log 2>&1 &
env -u SHELLOPTS bash benchmarks/harness/turn_ttft.sh --dry-run STEP=t1a   # the exact command of a step
python3 -I benchmarks/harness/turn_ttft.py classes <boot>/t1a.jsonl <boot>/t1b.jsonl   # class table of any run
```

**Quality co-gate** (`quality_multiturn.py`, review finding 1): single-turn probes never run a clip step, so the
probe is a few-shot multi-turn GSM8K.
- Each prompt has 120 solved items as user / assistant turns, then the question: ~8.2k tokens, 7 clips at gap 1,024.
- Greedy, thinking off, 200 questions.
- Run it on the held L and B boots: `python3 -I benchmarks/harness/quality_multiturn.py --out <boot>/qmt.jsonl`.
- Compare with `--compare L/qmt.jsonl B/qmt.jsonl`.
- `--vary-exemplars --conc 1` makes every prompt fully cold, which measures the many-clip cold cost solo.
- `--chain 4 --exemplars 8` runs 50 conversations of 4 questions that re-send the model's **own** answers as history:
  the quality probe of own-output reuse (gold exemplars never hold a generated answer). `tools/needles.py --own-turn`
  is its needle counterpart (a passphrase from the document and a code from the model's own previous answer).

**GPU lock:** `boot`, `cold`, `seed` and `guard` take the [GPU job lock](#gpu-job-lock) before they stop production.

- They end the previous hold first, then wait up to 120 s for the lock: a released hold can keep it for a moment
  after its `DONE` file appears.
- The held `warm_bracket.sh` inherits the lock and keeps it after the step exits, until `release` or `end`.
- A guard whose `warm_bracket.sh` exits non-zero fails the step.
- A hold that writes no `DONE` within 10 min of its `RELEASE` (dead without its trap, or stuck) has its engine taken
  down by `release` (log saved first). So the restore never meets it on the cards
  ([pass 7, V2](../../docs/notes/code-review-ops-pass7-2026-12-13.md#v2-the-restore-rule-starts-production-beside-an-orphaned-harness-engine)).

Unit tests: `python3 -m unittest tests.test_turn_ttft`. They cover the classifier on the trimmed fixture
`tests/fixtures/turn_ttft`, chain and re-send against the mock engine's `/v1/chat/completions`, the report and the
dry runs.

## Comparing with vLLM

- Start the vLLM recipe (its compose file, service `dsv41-flash-exl3`, on port 8001) and wait until it serves.
- Warm it with one request.
- Then run the same workloads against it.

Only `decode.sh`, `long_ctx.sh`, `prompts.sh`, `agent_tail.sh` and `quality.sh` support `SERVER=external` (not
`mixed.sh`, `repro196.sh` or `warm_bracket.sh`).

The 2026-12-08 comparison in [BENCHMARKS.md](../../BENCHMARKS.md) ran
[`final.sh`](../results/agents/final-vllm-20261209/final.sh), which adds `tools/long_decode.py --external` (C6/C1 404k)
and `tools/six_streams.py --baseline` (the prime) to the drivers below:

```bash
SERVER=external CLIENTS="1 4 6" VARY=7 ./decode.sh vllm-decode
SERVER=external WORDS=127000 ./long_ctx.sh vllm-400k      # run twice: vLLM compiles kernels for new shapes on first use
SERVER=external ./prompts.sh vllm-prompts                 # uses --no-metrics automatically
```

The app fixture (planning and default sets, C1 and C3, T = 0 / 1) and the six-edit cold wave against vLLM have their
own driver, [`vllm_reference.sh`](vllm_reference.sh). It:

1. stops production (and refuses while the inference GPUs are still busy);
2. boots `VLLM_COMPOSE` (the recipe's compose file; required) with a fresh LMCache disk dir and warms up;
3. runs each arm of `ARMS` with vLLM's `/metrics` (`vllm:spec_decode_*` counters) saved before and after;
4. restores production on EXIT.

vLLM reads thinking and effort from `chat_template_kwargs` (`app_build.py --chat-template-kwargs`, `CTK` in the
driver). Run it with nohup:

```bash
VLLM_COMPOSE=<recipe compose file> nohup env -u SHELLOPTS bash benchmarks/harness/vllm_reference.sh benchmarks/results/agents/<dir> > <dir>/driver.out 2>&1 &
```

First run: [vLLM planning reference](../reports/vllm-planning-reference-20261211.md).

**vLLM under nsys** ([planning-gap round 2](plans/planning-gap-round2.md) step 1): `VLLM_EXTRA_COMPOSE` adds compose
files after the driver's own; [`nsys-vllm.yml`](nsys-vllm.yml) runs the recipe's entrypoint under `nsys launch`
(CUDA graphs traced per node), and the arm [`vllm_nsys_arm.sh`](vllm_nsys_arm.sh) starts a planning T = 1 client and
captures `DUR` seconds after `DELAY`. Analyse the export with `analysis/nsys_vllm_step.py`.

## Analysis (`analysis/`)

| Script | Input | Output |
|---|---|---|
| `compare_outputs.py` | two decode JSONL files | identical (wave, function) greedy outputs; run after any change that should not alter arithmetic |
| `summarize_decode.py` | decode JSONL | mean tok/s over non-warm-up waves, output hashes |
| `decode_matrix.py` | the decode matrix's `<run>-<ctx>-c<N>.jsonl` / `-prime.jsonl` (`decode.sh` with `DISTINCT=1 PRIME=1`) | aggregate, per-client and slowest-client tok/s per cell and run, means of the two runs per engine, Δ %, prompt sizes, warm first tokens |
| `nsys_busy.py` | nsys sqlite | busy fraction per GPU, either GPU, GPU-or-copy |
| `nsys_gaps.py` | nsys sqlite | CUDA API totals, largest idle gaps by kernel transition |
| `nsys_gap_api.py` | nsys sqlite | what the host did inside each GPU idle gap (API call, host code, latency, dependency) |
| `nsys_families.py` | nsys sqlite (`WW_NVTX=1`) | per decode step: busy / one-GPU-alone / both-idle ms, GPU ms by kernel family and by NVTX phase, host time per NVTX range, H2D/P2P copies by size (expert fetches), what the engine thread did while both GPUs were idle, per-layer phase windows |
| `nsys_range_api.py` | nsys sqlite, comma-separated NVTX range names | per step: host time inside each range on the engine thread, split into CUDA API calls (one row per correlation id, calls and ms) and host code |
| `nsys_vllm_step.py` | nsys sqlite of a graph-replay decode (vLLM under `nsys-vllm.yml`), or of the engine with `STEP_KERNEL=^gather_embed$` | per step and device: kernels in target replays / other replays / eager, runtime API, kernel families (all-reduce, router, experts, attention, GEMM, norm, sampling, drafter), copies, the largest idle gaps by kernel transition, both / one / neither busy ([round-2 note](../../docs/notes/planning-gap-round2-2026-12-13.md)) |
| `nsys_overlap.py` | nsys sqlite (`WW_NVTX=1`) | per decode step: time both GPUs run work, one GPU alone, neither (`hop_poll` spins are not work), and the kernel families that run while the other GPU has no work ([planning gap ledger](../../docs/notes/planning-gap-ledger-2026-12-12.md)) |
| `nsys_select_phase.py` | nsys sqlite | per drafter window: the select phase on the host clock, split into the forward's GPU tail and the device span; more breakdowns below ([round-2 note §10](../../docs/notes/planning-gap-round2-2026-12-13.md#10-measured-the-drafters-select-phase-the-device-side-gate-not-built-2026-12-13)) |
| `nsys_route_readback.py` | nsys sqlite (`WW_NVTX=1`) | route read-back (`res_wait`) split into GPU wait (until the awaited copy and the kernel before it finish) and API overhead (copy done → call returns), per step and per call, from CUPTI event-sync and event-record rows |
| `nsys_dep_gaps.py` | nsys sqlite | which cross-GPU copy or kernel a dependency gap waited for |
| `nsys_callchains.py` | nsys sqlite, API names | time per API call by native caller (CUDA backtraces) |
| `nsys_kernel_shapes.py` | nsys sqlite | distinct launch shapes per kernel (CUDA-graph feasibility) |
| `perf_cuda_api.py` | `perf script` output | engine thread samples per CUDA call vs host code |
| `prefill_timing.py` | server log with `docker logs -t` timestamps from a `WW_PREFILL_TIMING=1` boot (+ the prime JSONL) | per prompt chunk: time by position bucket, host phase split, inter-chunk gaps (prefix stores), session order (round robin), prefill ends and first-token delays (r78) |
| `prefix_tier_replay.py` | a session W-style burst arm (`runs/server.log.gz`, `runs/metrics-*-after.json`, `runs/flags-boot.json`, `prefix.ls`) | the RAM prefix tier replayed entry by entry through the prime, C6 wave 0 and wave 1; more below ([note §9](../../docs/notes/burst-ttft-and-share-extents-2026-12-13.md#9-round-2-what-the-ram-tier-held-and-the-chain-rule-2026-12-13-cpu)) |
| `nsys_prefill.py` | nsys sqlite of a `WW_NVTX=1` prompt capture + the same timestamped log | per prompt chunk: per-GPU busy, both / one / neither busy, kernel families, copies by kind (pinned host → device counted as H2D even when CUPTI says PtoP) with the time no kernel ran, NVTX host ranges (r78) |

More output of two of the tools:

- `nsys_select_phase.py` also shows kernels by family, device-B idle by what precedes and follows it, and host time
  blocked per synchronous copy (`--dump N`: one window's timeline).
- `prefix_tier_replay.py` runs the replay under `oldest`, `burst` or `chain` (+ protect). It shows which
  `last_prefix` is lost and why, and wave-1 RAM / disk. Under the measured rule it checks RAM bytes, burst counters
  and restore sources against `/metrics`.

## Kernel microbenchmarks

`kernels/gemv_bench.cu`: cold-weight expert/dense GEMV at production shapes (rotating weight copies
so every launch reads HBM), production kernel vs split and prefetch variants.

- Build with `nvcc -O3 -arch=sm_120 -Inative -o gemv_bench benchmarks/harness/kernels/gemv_bench.cu` from the repo root.
- Run `./gemv_bench <cuda-device>` on an idle GPU.

Per-kernel micro harnesses from earlier rounds are in `../micro/`.

## Hang and fault capture (`hang/`)

| Script | Does |
|---|---|
| `hang/hang_watchdog.sh <out-dir> <label>` | Beside a boot: captures a hang once and stops the container ([watchdog](#hang-watchdog)) |
| `hang/hang_stacks.sh stacks <container> <out-prefix>` | gdb sidecar (`ds4-gdb:local`, `--pid=container:`, `SYS_PTRACE` only): 2 symbolised `thread apply all bt` samples 5 s apart, per-thread state/wchan, `/proc/<pid>/maps`, a `verdict=symbolised` line |
| `hang/hang_stacks.sh cudacore <core> <binary\|container\|image> <out>` | `cuda-gdb target cudacore` on a GPU core (exception, kernel, `$errorpc` disassembly, warps, registers), no GPU used |
| `clear_mode3_hang.sh [--dry-run]` | R3-4 hang-clearance plan (5 light-nsys gates, mode 3 x3 / mode 1 x2, then 2 abx mode 3 with cores) ([clearance run](#clear-mode3-hang)); see [hang-capture boots](#hang-capture-boots) |

<a id="hang-watchdog"></a>`hang/hang_watchdog.sh`:

- It fires once, on whichever comes first: `/health` answers 503 `down` (the engine's step hang or another fault),
  or `/metrics` shows active requests and `processed_tokens` frozen for 5 min.
- It then writes `HANG-<label>`, dumps host stacks, triggers a user GPU core if the boot armed one, runs cuda-gdb on
  any core, saves the log and stops the container.
- It closes every inherited descriptor first (never the holder of the [GPU job lock](#gpu-job-lock)) and ends on its
  own once the container is gone.
- `confidence_trace_boot.sh` registers it in `HARNESS_BG_PIDS`; `warm_bracket.sh` kills it in its own handler.

<a id="clear-mode3-hang"></a>`clear_mode3_hang.sh`:

- It holds the [GPU job lock](#gpu-job-lock) for the whole run; its arms inherit it.
- Its exit trap alone restores production at the end; the `session.sh` copy's own restore line is dropped
  ([pass 7, V5](../../docs/notes/code-review-ops-pass7-2026-12-13.md#v5-clear_mode3_hangsh-runs-a-session-without-the-lock-and-restores-around-the-rule)).
- It defaults to `${WW_IMAGE:-white-whale:latest}` + the main checkout (`IMG=` / `WT=` override).

- <a id="hang-capture-boots"></a>**Hang-capture boots keep the engine up** (since 2026-12-13,
  [API pass 4, P1](../../docs/notes/code-review-api-pass4-2026-12-13.md#p1-the-engine-watchdog-races-the-harnesss-hang-forensics)):
  - Boots with the watchdog or GPU cores pass `lib.sh` `HANG_CAPTURE_ENV` (`WW_FAULT_EXIT_SECONDS=0`):
    `warm_bracket.sh` (`WATCHDOG=1` or `CORES=1`, in `SESSION_ENV`), `confidence_trace_boot.sh`, `clear_mode3_hang.sh`.
  - Why: the engine's fault exit ends the process about 95 s after its step-hang verdict (`WW_STEP_HANG_S`, 300 s),
    in the middle of the stacks, the GPU core (up to 180 s) and cuda-gdb.
  - With 0 the engine still reports `down` on `/health` and in the log (`engine down: step hang: ...`) and refuses
    admissions; the watchdog's `docker stop`, the driver's teardown or the operator stops it.
  - `BOOT_ENV=WW_FAULT_EXIT_SECONDS=30` measures the exit itself.
  - The fault greps match the engine's own line: `lib.sh` `FATAL_RE` (shell drivers) and `warm_bracket.py` `FATAL`
    (Python drivers, `prefix_grid.py scan`, `turn_ttft.sh`) include `engine down:` and `step hang:`
    (`tests/test_harness_hang.py`).
- `clear_mode3_hang.sh`: the default image was `tp2-r73-20261207`, which predates the `WW_*` rename and is refused by
  the image gate; run 2026-12-07 (r74): all clean, mode 3 promoted.
- The sidecar shares only the PID namespace, so gdb must read the engine's files through `/proc/<pid>/root`
  (`set sysroot`). With gdb's default `target:` sysroot it needs `CAP_SYS_ADMIN` to `setns`, gets EIO for the
  executable and every library, and prints only `??` frames (r3-kernels GX3, 2026-12-06).
- Release builds keep `.symtab` and line tables (`debug = 1`), so nothing else is needed.
- Run `cuda-gdb` with `env -u SHELLOPTS` (it is a bash wrapper).

## Older script names in the ledger

Ledger rows up to round 42 name the scripts as run from `/tmp/c46`. Equivalents here:

| Ledger name | Harness |
|---|---|
| `run.sh`, `run2`/`run3`, `summ.py`, `agg.py` | `decode.sh` (+ `analysis/summarize_decode.py`) |
| `pt.sh`, `ptx.sh`, `cold.sh` | `prompts.sh` |
| `rep16.sh`, `rep33.sh` | `mixed.sh` |
| `repro196.sh` | `repro196.sh` |
| `tailq.sh` | `agent_tail.sh` |
| `vfull.sh`, `vtable.py` | the drivers with `SERVER=external` |
| `prof-c6nvtx.sh`, `prof-tail.sh`, `gapapi.py`, `depgap.py`, `cc.py` | `profile.sh` + `analysis/nsys_*.py` |
| `pstk2.py` | `perf_capture.sh` + `analysis/perf_cuda_api.py` |
| `hashcmp.py` | `analysis/compare_outputs.py` |
| `/tmp/gemvbench/bench2.cu` | `kernels/gemv_bench.cu` |

## Pitfalls

<a id="pitfalls-we-hit"></a>

- **Settings order.** A driver that exports its own defaults after the caller's arguments silently
  ignores them (the 2026-12-02 mixed runs ran with async peer prefill on). Here
  `apply_env` exports `production.env` first and the arguments last.
- **Fresh-boot vs mixed state.** Changes that looked +8 % on fresh 400k runs regressed or faulted
  after earlier sessions; always also run `mixed.sh` and the essay check.
- **First request after boot** pays one-time costs; `prompts.sh` warms up first. vLLM's first
  long-context wave compiles kernels: compare its later waves.
- **Profile timing.** Captures at the start of a decode wave include prefix restores (large H2D copies).
  - `profile.sh`'s `DELAY=218` was calibrated to land ~15 s into the first wave after a ~203 s prime.
  - The r82 settings prime six 400k essay contexts in ~181 s (untraced, BENCHMARKS.md) and the waves take ~19–22 s,
    so 218 s now falls near the end of the second wave; the traced (`WW_NVTX=1`) prime was not re-timed.
  - Recalibrate `DELAY` from a traced prime before relying on the capture window.
- **Noise.** C6 waves vary ±8 % (the band quoted in the r69–r82 reports); compare runs from the same session and repeat close calls.
