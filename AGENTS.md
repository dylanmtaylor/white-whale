# AGENTS.md

Working notes for coding agents (and people) in this repository. The README is the human summary; this file says how to
work here safely: where facts live, how to build and test, what the benchmarking rules are, and what never to do.
Code conventions are in [CONTRIBUTING.md](CONTRIBUTING.md); documentation rules are in the
[documentation guidelines](docs/documentation-guidelines.md).

## What this repository is

- White Whale: a native Rust + CUDA TP2 inference engine for DeepSeek V4.1 Flash (EXL3 3-bit pack) on two RTX PRO 6000
  Blackwell GPUs. Served as one container (`white-whale`) with an OpenAI-, Anthropic- and DeepSeek-compatible HTTP API
  ([API.md](API.md)).
- It was built and tuned on one workstation ([docs/workstation.md](docs/workstation.md)); every published number comes
  from it. Other hosts that meet [docs/requirements.md](docs/requirements.md) can run it but are untested.
- The model files are never modified. Drafter retraining is off the table; all optimisation is engine-side.

## Layout

| Path | What |
|---|---|
| `src/` | Engine (Rust); `src/main.rs` CLI, `src/api*.rs` HTTP API, `src/moe*.rs` experts, `src/prefix*.rs` prefix tier, `src/runtime_flags.rs` `/admin/flags` |
| `native/` | CUDA kernels (sm_120 only) |
| `ww-top/` | CUDA-free dashboard library + `ww-top` binary; the engine exposes it as `white-whale top` ([docs/dashboard.md](docs/dashboard.md)) |
| `compose.yml`, `deploy/` | Compose files, the TP2 production profile (`deploy/profiles/tp2-prefill.yml`), the single-file published-image compose (`deploy/compose.published.yml`), image build (`deploy/build-image.sh`), `.env.example` |
| `tools/` | Host-side tools: `configuration.toml` + `gen_configuration.py` (source of CONFIGURATION.md), `app_build.py` (agent fixtures), `check_links.py`, `check_names.py`, `gen_notes_index.py`, `env_rename.py`, `test_all.sh`, `test_gpu.sh`, `ww_build.sh` (build wrapper), `ww_measure.py` |
| `benchmarks/harness/` | The benchmark harness: `warm_bracket.sh`, `lib.sh`, per-lever drivers, `plans/` (written before GPU time), `analysis/` |
| `benchmarks/experiment-ledger.md` | The experiment record. Its "Open items" section is the to-do list. There is no TODO.md |
| `benchmarks/reports/` | Dated session records (never rewritten) |
| `benchmarks/results/` | Raw data per session (large; some subtrees gitignored) |
| `docs/` | Deep dives ([docs/README.md](docs/README.md) is the index); `docs/notes/` dated notes with a generated index |
| `CHANGELOG.md` | Production image history, newest first |
| `FINDINGS.md` | The optimisation journey: what worked, what did not, why |

## Where facts live (one place per fact)

| Fact | Owner |
|---|---|
| Current comparison with vLLM | [BENCHMARKS.md](BENCHMARKS.md) |
| Every flag, setup variable, route, CLI flag | [CONFIGURATION.md](CONFIGURATION.md), generated: edit `tools/configuration.toml`, then `python3 tools/gen_configuration.py` |
| What production runs and ran | [CHANGELOG.md](CHANGELOG.md), [docs/workstation.md](docs/workstation.md) |
| Experiment results, verdicts, open items | [benchmarks/experiment-ledger.md](benchmarks/experiment-ledger.md) |
| Engine internals | [docs/engine.md](docs/engine.md) |
| Conventions for code changes | [CONTRIBUTING.md](CONTRIBUTING.md) |
| How documentation must look | [docs/documentation-guidelines.md](docs/documentation-guidelines.md): the document map, truthfulness and form rules |

Dated notes and reports are records: append a dated correction, never rewrite them.

## Build and test

Details: [docs/testing.md](docs/testing.md), [docs/setup.md](docs/setup.md).

```sh
# Every cargo or image build on the workstation goes through the wrapper (below)
B="env -u SHELLOPTS bash tools/ww_build.sh"
# Host build (CUDA toolkit needed, no GPU): the production features are always on
$B cargo build --release --locked --features recipe-prefill,flashinfer-prefill   # WW_FLASHINFER_DIR defaulted
# Tests (no GPU)
$B cargo test --release --locked --features recipe-prefill,flashinfer-prefill
python3 -m unittest discover -s tests -p 'test_*.py'
env -u SHELLOPTS bash tools/test_all.sh          # every host-side check in one go (its cargo steps use the wrapper)
$B deploy/build-image.sh host white-whale:<sha>  # the image
# Docs checks (run before every docs commit)
python3 tools/check_links.py && python3 tools/check_names.py
python3 tools/gen_configuration.py --check && python3 tools/gen_notes_index.py --check
# GPU tests (two inference GPUs, the model pack): tools/test_gpu.sh (its cargo test uses the wrapper)
```

- **Builds go through `tools/ww_build.sh`** (agents and people), never a bare `cargo` or `build-image.sh` on the
  workstation. It runs the command in a memory-capped user scope, so a build can no longer push the host into the
  memory pressure that got the terminal killed on 2026-12-09. The scope:
  - memory 24 GiB high / 32 GiB max, also for all concurrent builds together;
  - nice 10;
  - CPUs 12–23, 36–47.
- It is **measurement-aware**: it freezes the build while a benchmark is in a timed window (the harness marks them,
  [Benchmarking rules](#benchmarking-rules)) and thaws it afterwards. Builds may therefore run beside a GPU session,
  between its windows; results stay unaltered.
  - `cargo test` compiles as a freezable build, then runs its tests unfrozen once no GPU session is in progress (no
    window, no live harness driver; a freeze stops the test threads but not their clocks).
  - The test phase sees no GPU: with `CUDA_VISIBLE_DEVICES` unset the wrapper runs the tests with
    `CUDA_VISIBLE_DEVICES=`. A caller that sets it non-empty gets the GPU job lock (`WW_BUILD_TEST_LOCK` defaults to
    `WW_GPU_LOCK`; exit 75 while another job holds it), as `tools/test_gpu.sh` does
    ([review 2026-12-15, C](docs/notes/review-transient-floor-and-draft-pinned-2026-12-15.md#c-the-gpu-job-lock-gap)).
  - Run `tools/test_all.sh` directly, not through the wrapper.
  - A window of the build's own caller (a session script that builds inside its `ww_measure.py run` window) does not
    hold the build; any other wait ends after `WW_BUILD_MAX_WAIT_S` (default 7200 s) with exit 2.
  - A wrapper killed with SIGKILL (systemd-oomd) does not orphan its build: its watchdog stops the build and frees the
    locks.
- **Shared target directory** (`~/.cache/white-whale-target`): worktrees reuse each other's compiled dependencies.
  Cargo judges freshness by file times, so the wrapper cleans the workspace's own packages when another checkout
  built last; one build at a time per directory. `WW_BUILD_TARGET=` opts out (the checkout's own `target/`).
- **nvcc object cache** (`~/.cache/white-whale-nvcc`, outside every target directory): `build.rs` compiles the CUDA
  units in parallel and copies unchanged ones from the cache, so the wrapper's clean costs the Rust compile only
  ([Native build](docs/setup.md#native-build)).
- `tools/ww_build.sh --status` shows open windows, waiting reasons and running builds; the interface and every
  variable: its header and [CONFIGURATION.md](CONFIGURATION.md#harness-variables).
- Transition: the wrapper still honours `/tmp/ww-cargo.lock` (it waits while a session holds it, and holds it shared
  while it builds) and waits while a harness engine runs under a driver that predates the timed-window markers. The
  lock goes away once no session takes it.
- `cargo test` without the two features links a smaller binary; the image is always built with both.
- The image: `deploy/build-image.sh host` (fast, host toolchain) or `deploy/build-image.sh source` (self-contained
  Docker build). Release tags `v*` publish `ghcr.io/theogravity/white-whale:<version>` and create the GitHub Release
  from the CHANGELOG section.
- Image rules ([Operate, Image selection](docs/operate.md#image-selection)):
  - a build is `white-whale:<sha>` and moves `white-whale:latest` only with `LATEST=1`;
  - `LATEST=1 deploy/build-image.sh promote <image>` moves it to an existing, tested image;
  - every move of `white-whale:latest` first tags the image production runs (the pin, else `latest`)
    `white-whale:previous`, a host-wide docker tag that `tools/ww rollback` goes back to;
  - the production pin `WW_TP2_IMAGE` lives in one file (the bridged env file, else `deploy/.env`), and only
    `tools/ww switch-image <image>` / `switch-image latest` change it.
- **Tests never touch the host** ([Test sandbox](docs/testing.md#test-sandbox)): every test module imports
  `tests/_sandbox.py` first (docker, nvidia-smi and systemd are deny stubs; markers, locks and `WW_PROD_REPO` are
  private). Never run a test, or a script from a test, outside it.

## Engine conventions

- New flags are runtime-switchable through `/admin/flags` unless the flag's `note` in `tools/configuration.toml`
  states why it must be boot-only ([CONTRIBUTING.md](CONTRIBUTING.md)). Runtime flags let a bracket flip settings on
  one primed engine instead of booting per arm.
- `WW_*` environment names are the only ones read; the pre-rename prefix was retired on 2026-12-15
  ([docs/names.md](docs/names.md)).
- Every setup value (GPUs, paths, port, key, image tag) is a `WW_*` variable with a default; never hard-code this
  workstation's values in code or compose ([docs/setup.md](docs/setup.md)).
- Secrets: `WW_API_KEY` (unset = open server). Never print or commit a key; grep a diff for `sk-` before committing.
- Builds are portable x86-64 by default (the published image) ([docs/setup.md](docs/setup.md#build-the-image)).
  - A native build (`WW_TARGET_CPU=znver5|native` on `deploy/build-image.sh`) is allowed when the host supports it
    and a side-by-side measurement shows a significant end-to-end gain. Record both columns in the ledger.
  - Prefer runtime CPU dispatch (sha2, blake3 do it) when it reaches the same number.

## Benchmarking rules

The harness and its drivers: [benchmarks/harness/README.md](benchmarks/harness/README.md). The rules below are the
ones that produced wrong conclusions when skipped (details in FINDINGS.md, "Traps").

| Rule | Why |
|---|---|
| Write the plan (`benchmarks/harness/plans/<name>.md`) before GPU time: arms, gates, commands, time budget | GPU hours are the scarce resource |
| Identity gate on every arm: greedy outputs hash-identical to the reference (the 1214 pack since 2026-12-14: `61da3309f2d4` planning, the `warm_bracket.py` references for the standard fixtures; both with `WW_PREFIX_TURN_STEPS=0`, which the harness pins: turn steps give planning `04b240a7b7a0`; [session pack-1214](benchmarks/reports/session-pack-1214-20261214.md)) | A speed lever that changes text is a defect, not a result |
| Two samples max per measurement; at temperature 1 the repeats use **different `--seed-base` values** | A seeded T=1 run with one client is near-deterministic: one seed base is one sample |
| Compare drafters across engines only on identical text (teacher-forced) | Acceptance per round depends on the text being drafted |
| Multi-client greedy references need `WW_HEAD_PARALLEL_MIXED=1` and a stated regime (fresh vs replayed prefixes) | The prompt-attention path used to depend on concurrent decode |
| Net-benefit rule: promote a lever that gains somewhere and is flat elsewhere; reject on a clear regression | Levers that win on one fixture and lose on another are rejected |
| Prefer runtime arms on a held engine (`HOLD=1`) to cold boots; slope-only arms use the shortest identity fixture | Minutes per arm instead of tens of minutes |
| Leave production on the best qualified configuration after every session, and verify it is healthy | The engine is in daily use |
| Roll = promote the session-tested image, never rebuild HEAD at roll time ([how](#rolling-production)) | Sessions AB and AC rolled with a manual tag, and a roll-time rebuild ships a binary no session ran ([history](#rolling-production)) |
| Every harness run restores production at its end when production is down on the production host ([details](#restoring-production)) | Session T: the old rule (restore only when production was up at the run's start) left it down for 2 h 10 min |
| One GPU job at a time: every harness boot and GPU test target holds the GPU job lock ([details](#one-gpu-job-at-a-time)) | Drivers booted beside running GPU tests, and GPU tests entered a session between its boots ([ops review pass 6, U1 / U2](docs/notes/code-review-ops-pass6-2026-12-13.md#3-new-findings-next-tier)) |
| Every command under ~10 minutes; long jobs in the background with periodic polls | Long foreground commands cannot be interrupted or redirected |
| Mark every timed window: drivers call `measure_begin <label>` / `measure_end` (`lib.sh`) around each client run whose times are results, not around boots, primes, identity gates, image builds or analysis; session scripts wrap such runs in `python3 tools/ww_measure.py run <label> -- <cmd>` | `tools/ww_build.sh` freezes builds only inside marked windows; an unmarked measurement can share the host with a build |

Production must be restored at the end of every session (an `EXIT` trap in the driver), and scratch prefix tiers
deleted. Watch the kernel [Xid](docs/glossary.md#xid) count before and after every boot; a new Xid stops the session.

### Rolling production

- Promote the image the session tested: `LATEST=1 deploy/build-image.sh promote white-whale:<sha>` (a retag) or
  `tools/ww switch-image white-whale:<sha>` (a pin). Then `tools/ww down && tools/ww up`.
- Never a manual `docker tag … white-whale:latest` or a hand edit of `WW_TP2_IMAGE`
  ([Image selection](docs/operate.md#image-selection)).
- Why:
  - sessions AB and AC rolled with a manual tag; the conditional tag rule and a second pin file split the launchers
    ([ops review pass 4, S1 / S2](docs/notes/code-review-ops-pass4-2026-12-13.md));
  - a `LATEST=1` rebuild at roll time ships a binary no session ran
    ([pass 5, T2](docs/notes/code-review-ops-pass5-2026-12-13.md#t2-latest1-promotes-a-rebuild-not-the-tested-image)).

### Restoring production

Every harness run restores production at its end (normal exit, error or signal) when it is down, whatever its state
at the start. Code: `lib.sh` `install_restore_trap` + `restore_at_exit`; test: `tests/test_harness_restore.py`.

- It restores on the production host: `deploy/.env`, `STOP_PRODUCTION=1`, or a production stop earlier in the session.
- `NO_RESTORE=1` is the only opt-out. `KEEP=1` keeps the harness engine, so production stays down.
- The last output line is `production: up` or `production: DOWN`; the decision is in `<out>/restore.log`.

### One GPU job at a time

- Every harness boot and GPU test target holds the GPU job lock (`WW_GPU_LOCK`, `lib.sh` `gpu_lock_take`).
  Held by another job: exit 75, nothing stopped.
- A session script takes it once, and every driver and `tools/test_gpu.sh` it runs inherits it
  ([GPU job lock](benchmarks/harness/README.md#gpu-job-lock)):
  `exec 9>>"${WW_GPU_LOCK:-/tmp/ds4-gpu-job.lock}"; flock 9; export WW_GPU_LOCK_FD=9`.

## Records

- A session produces: a report in `benchmarks/reports/`, a ledger entry plus an updated status line and open items, the
  raw data under `benchmarks/results/agents/<session>/`, and a CHANGELOG entry if production changed.
- A design study produces a note in `docs/notes/` (header comment with `status:` one of open, promoted, measured,
  rejected, superseded, record) and a plan in `benchmarks/harness/plans/`; run `python3 tools/gen_notes_index.py`.
- Rejected ideas stay recorded with their reopen trigger so they are not proposed again.

## This workstation versus other hosts

- On the benchmark workstation the engine is one entry of a private model-rotation tool behind a LiteLLM proxy. The
  tool is named in `docs/workstation.md` and lives in a separate internal repository.
- Nothing in this repository requires it:
  - `compose.yml` with the TP2 profile is the full production definition;
  - `deploy/compose.published.yml` is the same definition in one file for the published image;
  - the public `tools/ww` starts, stops and inspects it (`up`, `down`, `status`, `env`, `logs`, `client`;
    [Operate](docs/operate.md#commands));
  - the benchmark harness restores production with `tools/ww up`.
- Treat any mention of that tool outside `docs/workstation.md` and the dated records as a defect
  (`tests/test_ww.py` enforces it).
- `~/llm` paths and `~/llm/models/.env` are that workstation's; the bridge is `WW_ENV_FILE`.
