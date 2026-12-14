<!-- status: record
conclusion: Fifth read-only review of build, operations and harness tooling on main ef3a08d7 (CPU only, stub PATHs). The pass-4 fixes (tag rule, one pin file, turn_ttft.sh refusals and CHAIN-DOWN, protocol line last, WW_BUILD_TEST_GATE) work as their fixed section says. Next tier: 3 Medium (T1 docs/testing.md still rolls latest by hand; T2 LATEST=1 promotes a rebuild, not the tested image; T3 the GPU test gate takes no GPU lock). Test isolation: no repo-wide guard exists; 3 unguarded sites (I1 the incident test still calls the real docker; I2 stub driver tests write the real /tmp/ww-measuring-protocol; I3 real systemd-run scopes) and 2 latent ones. One mechanism recommended: a tests/_sandbox.py deny-stub PATH plus one env helper.
link: code-review-ops-pass4-2026-12-13.md
-->
# Code review, fifth pass: build, operations and harness tooling (2026-12-13)

Fifth read-only review of the engine's build, operations and harness tooling, for whoever fixes the findings. It
checks the [pass-4](code-review-ops-pass4-2026-12-13.md) fixes (its section 7) as merged, then the next tier, then
audits every test for real external effects (the class of pass 4's incident). Nothing was changed outside this note.

| Item | Value |
|---|---|
| Revision | `origin/main` `ef3a08d7` (merge of `fix/ops-pass4`) |
| Scope | `deploy/build-image.sh` tag rule, `tools/ww` pin commands, `turn_ttft.sh` end-of-step rule, `restore_at_exit` marker order, `WW_BUILD_TEST_GATE` and `tools/test_gpu.sh`; every test under `tests/`, `ww-top/tests/` and the Rust `#[test]`s |
| Method | CPU only. Every command ran behind a deny PATH (`docker`, `nvidia-smi`, `systemctl`, `systemd-run`, `journalctl` log their argv and exit 97) with private marker, lock and state paths and `WW_PROD_REPO` in `/tmp`. Probes used stub `docker`, stub `tools/ww` and a stub restore command |
| Not run | `tests/test_harness_restore.py`, `tests/test_warm_bracket.py`, `tests/test_portability.py`: their post-check or `tools/ww up` sends GETs to `127.0.0.1:8001`, where session AD's engine runs. Read instead; the `turn_ttft.sh` cases were re-run as own probes |
| Severity | High: production or data at risk without an operator mistake. Medium: a realistic path to a wrong result, a stuck session or production down. Test isolation (section 5) follows the brief: every unguarded site is High; the "Effect" column says what it does |

## 1. Checks run

| Command | Result |
|---|---|
| `python3 -m unittest test_ww` behind the deny PATH | `Ran 40 tests`, `OK`; deny log empty |
| The suite without the three modules above, behind the deny PATH (31 modules) | `Ran 404 tests in 109.018s`, `OK (skipped=20)`; deny log: `systemd-run --user --scope -q true`, `docker ps -q -f name=^white-whale$`, `journalctl -k -b` (section 5) |
| `test_harness_measuring` S4 and R5 cases (`WrapperFreeze`, stub `cargo` / `nvidia-smi` / `docker` / restore) | 3 tests OK |
| `turn_ttft.sh` probes (stub `docker`, stub `tools/ww` in a temporary `WW_PROD_REPO`, stub restore, private markers) | Section 2 rows S3 |
| `tools/test_gpu.sh --gpus-free probe` with an `nvidia-smi` that exits 9 | rc 0: the gate is open (Low) |
| Static reading: `docs/operate.md` "Image selection", `docs/testing.md`, `deploy/tag-alias.sh`, harness README, session AC's committed `session.sh` | Section 3 |

## 2. Pass-4 fixes

| Fix | Claim | Verified | Evidence |
|---|---|---|---|
| S1 tag | `latest` and the alias move only with `LATEST=1`; other values refused; a dirty tree warns; a pin is named, never a reason | Yes | `deploy/build-image.sh:53`, `:56`, `:60`, `:105-117`; `BuildImage` (4 cases) passes |
| S2 one file | The pin lives in `pin_file()`: the bridge, else `deploy/.env`; only that file is written | Yes | `tools/ww:546-549`, `:619-636`; `test_the_bridged_file_is_the_pin_file`, `test_a_shell_bridge_is_the_pin_file` pass |
| S2 atomic | Temp file in the same directory, fsync, rename; mode kept; owner kept as root | Yes | `tools/ww:598-616`; `test_switch_image_then_rollback_from_history` (new inode, mode kept, no temp file) |
| S2 refusals | Root-owned, read-only, missing bridge, unwritable directory: refused before any change | Yes | `tools/ww:578-595`; `test_refusals_change_nothing` |
| S2 `latest` / `unpin` | Both remove the pin line and record history | Yes | `tools/ww:639-660`, `:749-750`; `test_latest_and_unpin_remove_the_pin` |
| S2 both pinned | `up`, `env`, `switch-image`, `unpin`, `rollback` refuse; `status` shows `CONFLICT` | Yes | `tools/ww:557-575`, `:248`, `:380`, `:655`, `:692`, `:323-325`; `test_a_pin_in_both_files_is_refused_until_deploy_env_drops_it` |
| S2 source shown | `status` line `pin`, `env` line `image pin` and `pin_file` | Yes | `tools/ww:312-330`, `:365`, `:387`, `:397` |
| S3 line on every exit | Trap before the first check | Yes | `turn_ttft.sh:296` before `:298`; probe: release, `g1`, no image, bad argument, `report` and no `WW_BENCH_OUT` all end with a `production:` line |
| S3 refused steps | Never stop or start production | Yes | Probe after `CHAIN=1`: six refused or no-op steps, 0 restores; calls only `docker image`, `docker ps`, `ww status` |
| S3 `CHAIN-DOWN` | Written after a `CHAIN=1` step, removed once production runs; refused steps say why it is down | Yes | `turn_ttft.sh:278`, `:290`; probe: `production: DOWN (CHAIN=1 from the previous step)` |
| S3 `STEP=end` | No image needed; restores even when refused | Yes | Probe: `STEP=end WW_IMAGE=` rc 0, 1 restore; `STEP=end BAD` rc 2, 1 restore; no `WW_BENCH_OUT`: rc 2, 1 restore, `restore.log` in `$TMPDIR/turn_ttft-refused.*` |
| S4 marker order | Windows close first; protocol line goes after the restore | Yes | `lib.sh:380-385`; `turn_ttft.sh:271`, `:293`; probes: no protocol line left after any step |
| S4 gate | `WW_BUILD_TEST_GATE` after `wait_until_clear tests`, also nested; `test_gpu.sh` passes its GPU check per target | Yes | `tools/ww_build.sh:125-132`, `:136`, `:568-569`; `tools/test_gpu.sh:212-214`; `test_gpu_suite_waits_for_a_session_end_then_checks_the_gpus` passes |

Remaining gaps of the fixes, all Low (section 4).

## 3. New findings (next tier)

Nothing at High in the fixed code. Three Medium:

| Id | Severity | Finding | File:line | Trigger |
|---|---|---|---|---|
| T1 | Medium | `docs/testing.md` still rolls production by hand: `docker build -t white-whale:latest .`, a bare `cargo build`, and `docker compose … up -d --force-recreate` with an old profile stack | `docs/testing.md:159-162`, `:140` | An agent follows the FlashInfer section |
| T2 | Medium | The roll path "a `LATEST=1` build" rebuilds HEAD at roll time; nothing moves `latest` to the image a session tested | `deploy/build-image.sh:56`; `AGENTS.md:130`; `docs/operate.md` "Image selection" | Rolling from main after the candidate branch was merged with other commits |
| T3 | Medium | The GPU test gate is a point-in-time `nvidia-smi` check and takes no GPU lock; a session's gap between drivers has free cards and no protocol line | `tools/ww_build.sh:200-209`, `:292-305`; `tools/test_gpu.sh:160-167` | `test_gpu.sh` during a session whose production stays down between boots (`NO_RESTORE=1`, `CHAIN=1`) |

### T1. A documented manual roll

- **Evidence (read):**
  - `docs/testing.md:160`: `docker build -t white-whale:latest .   # the tp2-prefill.yml default (WW_TP2_IMAGE)`.
  - `:159`: `cargo build --release --locked …` outside `tools/ww_build.sh` (AGENTS.md: never a bare cargo).
  - `:162`: `docker compose -f compose.yml -f deploy/profiles/decode-round2.yml -f deploy/profiles/coding.yml -f
    deploy/profiles/concurrent-coding.yml -f deploy/profiles/tp2-prefill.yml up -d --force-recreate --no-build
    --wait`: project `models` from `compose.yml`, so it recreates the production container on three stale overlays.
  - `AGENTS.md:130` forbids exactly this ("never a manual `docker tag … white-whale:latest`").
- **Failing scenario:** an agent testing the FlashInfer path copies the block. `white-whale:latest` moves to an
  untested image without the alias; production restarts on the old overlays now, and every later harness restore
  (`tools/ww up`) starts that image.
- **Bounded fix:** replace the block with a `tools/ww_build.sh` build of a sha tag and `tools/ww switch-image`
  (or a link to [Image selection](../operate.md#image-selection)); drop the compose line.
- **Test to add:** `tests/test_docs.py`: no `docker build -t white-whale:latest`, no `docker tag … white-whale:latest`
  and no `up --force-recreate` outside `docs/notes/` and `benchmarks/`.

### T2. LATEST=1 promotes a rebuild, not the tested image

- **Evidence (read):**
  - `build-image.sh:56` adds the moving tags only to the image it builds now.
  - No command moves `latest` to an existing image: `deploy/tag-alias.sh` adds only the alias; AGENTS.md:130 forbids
    a manual `docker tag`; `tools/ww switch-image` pins instead.
  - Sessions test `white-whale:<sha>` built from a candidate branch (session AC: `IMG=white-whale:a6c6072`).
  - The roll then runs from the production checkout's HEAD. A dirty tree only warns (`:60`); `build.rs` compiles
    every `native/*.cu`, tracked or not (`build-image.sh:58-59`).
- **Failing scenario:** the candidate merges into main together with another branch. `LATEST=1 deploy/build-image.sh
  host` on main builds a binary no session ran; production follows it. The `switch-image white-whale:<sha>` path is
  exact, but the docs offer both as equal.
- **Bounded fix:** a promote mode that tags an existing image, e.g. `LATEST=1 deploy/build-image.sh promote
  white-whale:<sha>` (`docker tag` to both moving tags, then the drift check); docs: roll = promote the tested image.
- **Test to add:** `tests/test_ww.py` `BuildImage`: `DRY_RUN=1 LATEST=1 … promote white-whale:abc` prints two
  `docker tag` lines and no build; promote without `LATEST=1` or of a missing image is refused.

### T3. The GPU test gate takes no GPU lock

- **Evidence (read):**
  - The test phase waits for open windows and live protocol lines only (`ww_build.sh:200-209`); in `tests` mode
    `wait_until_clear` takes no lock (`:292-305`).
  - `test_gpu.sh` never takes `WW_GPU_LOCK` (`/tmp/ds4-gpu-job.lock`), which every harness boot holds
    (`warm_bracket.sh:172-173`, `prefix_grid.sh:125-126`).
  - Only drivers in `benchmarks/harness/` write protocol lines (`lib.sh:169-171`). Session scripts live in
    `benchmarks/results/agents/…` and boot with `NO_RESTORE=1` (session AC `session.sh`, `boot()`), so between two
    boots production is down, the cards are free and no line exists.
  - Today the legacy lock hides this for sessions that hold `/tmp/ww-cargo.lock` throughout (AB, AC): each target's
    compile phase waits on it. `turn_ttft.sh` sessions do not take it, and AGENTS.md plans to drop it.
- **Failing scenario:** `test_gpu.sh` runs while a `CHAIN=1` or `NO_RESTORE=1` session is between boots. The gate
  sees free cards; the GPU tests start; the session's next boot refuses ("inference GPUs … are in use", a broken
  session step) or, if both check at the same moment, both allocate on the same cards (OOM).
- **Bounded fix:** `WW_BUILD_TEST_LOCK=<file>`: after the wait and the gate the wrapper takes `flock -n` on it for the
  test phase (refused: exit 75); `test_gpu.sh` passes `WW_GPU_LOCK`.
- **Test to add:** `tests/test_harness_measuring.py`: a holder of the GPU lock, no protocol line, free cards: no
  target runs, exit 75.

## 4. Noted (Low)

- **`gpus_free` on a failing `nvidia-smi`:** `test_gpu.sh:162` ends in `|| true`, so an error reads as "free"
  (probe rc 0). The earlier UUID query catches a missing driver, not a transient failure at gate time.
- **`STEP=end` without `WW_BENCH_OUT`** restores only when the production checkout has `deploy/.env`: the session
  marker sits in the real session directory. Probe with no `deploy/.env`: rc 2, 0 restores, `production: DOWN`.
  The workstation has the file.
- **Refused step without `WW_BENCH_OUT`** checks only `compose.yml`'s container name (`turn_ttft.sh:247-251`), not
  `dsv41-flash-rust`.
- **`LATEST` is a generic inherited name:** an exported `LATEST=1` also tags every session candidate build
  (`build-image.sh:56` adds the moving tags to any TAG).
- **`ww up` refuses on a misplaced pin:** an unattended harness restore then fails (`RESTORE-FAILED`), for example
  after someone uncomments `#WW_TP2_IMAGE=` from `deploy/.env.example:33` on a bridged host. Loud and documented.
- **A SIGKILLed driver** drops its protocol line while its `tools/ww up` child still boots production.
- **Stale text:** `deploy/tag-alias.sh:3-6` ("A default build-image.sh run already sets the alias");
  `benchmarks/harness/README.md:51` (`white-whale:latest` "= `white-whale:013676d`").

## 5. Test isolation

### 5.1 The incident route

- `lib.sh:39-44`: without `WW_PROD_REPO`, a checkout with no `deploy/.env` (any agent worktree) restores production
  from the **main worktree**, the production checkout.
- Four test helpers strip every `WW_*` name before running a script: `clean_env` in `test_harness_measuring.py`,
  `test_names.py` and `test_portability.py`, `env()` in `test_turn_ttft.py` (`test_ww.py` `BuildImage` does the same
  inline; `test_harness_hang.py`'s `clean_env` keeps them).
- So a runner-level `WW_PROD_REPO` or `WW_RESTORE_CMD` does not reach those tests. The incident test ran from a
  worktree, kept the real `PATH`, and reached the production checkout's `tools/ww up` and the real `docker`.

### 5.2 Every test with an external-effect path

| Test | Command it can run | Guard | Verdict |
|---|---|---|---|
| `test_turn_ttft.py:729` `test_real_run_requires_the_session_dir` | `docker ps -q -f name=^white-whale$` (`turn_ttft.sh:250`) against the real daemon; one branch away from `restore_production` (the incident) | No: real `PATH`, `WW_*` stripped, cwd = the checkout | **I1 High** (in the deny log) |
| `test_harness_restore.py` `StubRunTests` (10 drivers), `TurnTtftEndOfStep`; `test_warm_bracket.py` `RealPathSafetyTests` | `_ww_marker /tmp/ww-measuring-protocol add "pid=… label=protocol driver=decode.sh …"` and `del` (`lib.sh:93`, `:171`, `:166`) | docker / nvidia-smi / journalctl / restore stubbed; marker paths not set | **I2 High** (read) |
| `test_harness_measuring.py:207`, `:582` `scope_available`, `WrapperFreezeScope` | `systemd-run --user --scope -q true` at import; `systemd-run --user --scope -q --unit=ww-build-… --slice=ww-build-test.slice …`; `systemctl --user show/freeze/thaw/kill ww-build-….scope` | Contained: own slice and unit names, 1 G / 2 G caps; no stub | **I3 High** by the brief (the import-time call is in the deny log) |
| `test_prefix_grid.py:405` `test_real_run_requires_an_image` | Real-mode `prefix_grid.sh`; refused at its first line (`:120`). The next lines: `docker image inspect`, `flock -n /tmp/ds4-gpu-job.lock`, `lib.sh`, `stop_production` | Check order only; real `PATH` and env | Latent (Medium): the incident's shape |
| The four `WW_*`-stripping helpers (5.1) | Whatever a script reaches after `lib.sh`'s worktree fallback: the production checkout's `tools/ww` | None survives the strip | Latent (Medium): the incident route |
| `test_harness_restore.py`, `test_warm_bracket.py` (post-check), `test_portability.py` `RestoreProduction` | `tools/ww status` / `up` against the stub docker, then `GET 127.0.0.1:8001/health` and `/v1/models` (`production_env` strips `WW_BASE` / `WW_PORT`) | Loopback, read-only | Low |
| `test_ww_env.py` `run_gate` | Generated `gate.sh`: `journalctl -k -b` | Read-only | Low (in the deny log) |
| `test_ww.py` (all classes) | `tools/ww` with `PATH` = a temporary `bin` only, `HOME` temporary, scratch repo; `test_the_real_changelog_parses`: `rollback --dry-run`; `BuildImage`: `DRY_RUN=1` in a temporary git repo | Yes | — |
| `test_names.py` | `lib.sh` sourced (reads the main worktree's `compose.yml`); compose function with a stub `docker`; `build-image.sh` / `tag-alias.sh` with `DRY_RUN=1` | Yes (read-only file access) | — |
| `test_portability.py` | `tools/ww up` / `down` through `restore_production` / `stop_production` with a stub `docker` first on `PATH`; a temporary main worktree with a stub `tools/ww` | Yes | — |
| `test_harness_measuring.py` `WrapperFreeze`, `WrapperTargetGuard`, `LibMarkers`, `BuildImageTargetDir` | `ww_build.sh`, `test_gpu.sh`, `lib.sh` with private markers, locks and state, `WW_BUILD_DOCKER` stub, stub `cargo` / `nvidia-smi` / `docker` / restore; `DRY_RUN=1` | Yes | — |
| `test_harness_hang.py` | `hang_watchdog.sh` with a stub `docker`, stub `hang_stacks.sh`, `METRICS_URL` on a local stub; `warm_bracket.sh --dry-run` | Yes | — |
| `test_turn_ttft.py` other `Driver` cases, `test_prefix_grid.py` dry runs, `test_warm_bracket.py` `ScriptTests` / `MockRunTests` | `--dry-run` / `--mock` | Yes | — |
| `test_api_conformance`, `test_app_build`, `test_c1_proxy`, `test_six_capacity`, `test_six_streams_proxy`, `test_prefill_overlap`, `test_think_styles`, other modules | Fixture replay, patched `urlopen` / `subprocess.run`, in-process loopback servers | Yes | — |
| Rust: `tests/engine_top.rs`, `ww-top/tests/stub.rs`, `src/api` and `src/api/shutdown` tests, `src/think_style/tests.rs`, `ww-top/src/gpu.rs` tests | `--no-gpu` against loopback stubs; `127.0.0.1:0`; `python3 -I`; `temp_dir()` with the pid. GPU tests are `#[ignore]` (only `tools/test_gpu.sh` runs them) | Yes | — |

### 5.3 High findings

**I1. The incident test still calls the real docker.**

- Command: `docker ps -q -f name=^white-whale$` from `turn_ttft.sh:250`, every suite run. Observed: the deny log
  holds exactly this line; the test still passes (it accepts `up` or `DOWN`).
- Its safety rests on one branch of `turn_ttft.sh`: a refusal without `WW_BENCH_OUT` exits before `lib.sh`. Any change
  that sources `lib.sh` first sends it, from a worktree, to the production checkout's `tools/ww up` again.
- Fix: run it with a stub `docker` on `PATH` (or under the mechanism in 5.4) and assert the stub saw only `ps`.

**I2. Stub driver tests write the real protocol marker.**

- A driver in `benchmarks/harness/` writes its line to `WW_MEASURING_PROTOCOL` at source time (`lib.sh:169-171`),
  default `/tmp/ww-measuring-protocol` (`:93`). The stub fixtures copy `os.environ` and never set it.
- Effect while a test runs (seconds per driver run, dozens of runs per suite): a real `ww_build.sh` test phase and
  `test_gpu.sh` wait ("a GPU session is in progress: driver decode.sh"); a running pre-protocol harness engine counts
  as marked, so builds beside it are not frozen. `_ww_marker` rewrites the shared file under its lock.
- Read, not run: the runs here set private marker paths. Whether a stub run also opens a window in
  `/tmp/ww-measuring` (which freezes real builds and waits up to 30 s for them) was not checked.
- Fix: the fixtures set `WW_MEASURING_FILE`, `WW_MEASURING_PROTOCOL` and `WW_BUILD_STATE_DIR` to temporary paths
  (done by 5.4).

**I3. Real systemd scopes.**

- `scope_available()` runs `systemd-run --user --scope -q true` at module import, also when other tests are selected.
- `WrapperFreezeScope` creates and freezes real transient scopes in `ww-build-test.slice`. Contained to test units,
  but a real effect on the user manager (the same one that holds the terminal scopes oomd watches).
- Fix: keep the class (it tests the workstation's mode) but make it opt-in (`WW_TEST_SYSTEMD=1`), and move the probe
  inside the skip decorator's call so import has no effect.

### 5.4 Repo-wide guard

- **Exists:** no. No `WW_TEST_*` or sandbox name in the repo (`SANDBOX_IMAGE` in `quality.sh` is unrelated); not in
  `tools/test_all.sh`, CI (`.github/workflows/ci.yml:64`) or `docs/testing.md:35`. Pass 4's fixed section names none.
- **Would anything in the repo have stopped the incident:** no. The deny `PATH` used for this review would have:
  `env()` keeps `PATH`, and `tools/ww up` first runs `docker image inspect`, which exits 97, so `ww up` dies
  ("image … is not present locally") before `compose up`.
- **Cost measured:** 404 tests behind it passed unchanged; it caught the three unstubbed calls above.

**Recommended mechanism (one): `tests/_sandbox.py`.** Every test module imports it first; a static test enforces it.
At import it:

1. creates a per-run `bin` with `docker`, `nvidia-smi`, `systemctl`, `systemd-run`, `journalctl` that append their
   argv to a deny log and exit 97, and prepends it to `os.environ["PATH"]`;
2. sets `WW_MEASURING_FILE`, `WW_MEASURING_PROTOCOL`, `WW_GPU_LOCK`, `WW_BUILD_LOCK`, `WW_BUILD_STATE_DIR`,
   `WW_PROD_REPO` and `WW_RESTORE_CMD` (the deny stub) to temporary paths in `os.environ`;
3. provides `_sandbox.env(**extra)`, the one replacement for the helpers in 5.1: it strips the caller's
   `WW_*` / `DS4_*` names and re-applies step 2; <!-- ww-env: legacy -->
4. fails the run at exit when the deny log is not empty.

- Tests that need a working fake `docker` already put theirs first on `PATH` (`test_ww.py` replaces `PATH`
  entirely); they keep working.
- Why not a `WW_TEST_SANDBOX=1` that makes `tools/ww` refuse `up` / `down` / `switch-image`: the helpers strip
  `WW_*`, and `test_portability.py` / `test_ww.py` run `tools/ww up` / `down` on purpose against a fake `docker`. The
  `docker` boundary is the one choke point every path reaches, the incident's included.
- `discover -s tests` does not import a `tests/__init__.py`, hence the per-module import plus the static test.
- Tests to add: the static import check; a test that runs `turn_ttft.sh STEP=g1` without `WW_BENCH_OUT` and asserts
  the deny log names only `docker ps`.

## 6. Not checked

- No GPU, no Docker, no build. `test_harness_restore.py`, `test_warm_bracket.py` and `test_portability.py` were read,
  not run (loopback GETs to the session's port).
- The production checkout and session AD's files were not opened; T3's session evidence comes from session AC's
  committed `session.sh`.

## 7. Fixed (2026-12-13, branch `fix/ops-pass5`)

The test isolation fix follows 5.4: one mechanism, `tests/_sandbox.py`, plus a second belt in the scripts. Its one
place: [Testing, Test sandbox](../testing.md#test-sandbox).

| Finding | Change |
|---|---|
| I1–I3, 5.1 | `tests/_sandbox.py`, imported first by every test module: deny stubs (`docker`, `nvidia-smi`, `systemctl`, `systemd-run`, `journalctl`: log argv, exit 97) first on `PATH`; private markers, locks, build state and target; `WW_PROD_REPO` a scratch checkout with a deny-stub `tools/ww`; `WW_RESTORE_CMD` a deny stub; `WW_BUILD_SCOPE=0`; a stub engine (`WW_TEST_SANDBOX_BASE`) |
| I1–I3 verdict | A test that reaches a deny stub fails unless it declares `_sandbox.expect_blocked(NAME)`; a blocked call outside a test fails the run at exit |
| 5.1 helpers | `_sandbox.env(**extra)` strips `WW_*` and legacy names, then re-applies the sandbox settings. The four stripping helpers and `test_ww.py` `BuildImage` use it |
| Second belt | `WW_TEST_SANDBOX=1` (set by the sandbox, `tools/test_all.sh` and CI): `tools/ww up`, `down`, `switch-image`, `unpin`, `rollback` and `deploy/build-image.sh` (not `DRY_RUN=1`) refuse with exit 3. `lib.sh` `production_env` keeps the `WW_TEST_SANDBOX*` names |
| Loopback probes | `tools/ww`, `tools/ww_env.py` `base_url`, `lib.sh` and `warm_bracket.sh` use `WW_TEST_SANDBOX_BASE` when neither `WW_BASE` nor `WW_PORT` is set: no test probes `127.0.0.1:8001` |
| Enforcement | `tests/test_sandbox.py`: the first import of every test module; every subprocess call (and Rust `Command::new`) that names `docker`, `nvidia-smi`, `systemctl`, `systemd-run`, `journalctl`, `tools/ww` or `build-image.sh` carries a `sandbox:` comment; runtime checks of the stubs, `env()`, the stub engine and the refusals |
| T1 | `docs/testing.md`: the FlashInfer block builds `white-whale:<sha>` through the wrapper and links [Image selection](../operate.md#image-selection); the GPU-suite block is `tools/ww down`, `tools/test_gpu.sh`, `tools/ww up`. `tests/test_docs.py` `NoManualRoll` rejects a manual roll in any command block outside the dated records |
| T2 | `LATEST=1 deploy/build-image.sh promote <image>`: checks the image exists, moves `white-whale:latest` and the alias to it, prints its revision label, builds nothing; refused without `LATEST=1`, for a moving tag or a missing image, and under `WW_TEST_SANDBOX=1` (no `tools/ww promote`). AGENTS.md: "Roll = promote the session-tested image, never rebuild HEAD at roll time"; also `docs/operate.md`, `CONTRIBUTING.md`, `docs/workstation.md` |
| T3 | `WW_BUILD_TEST_LOCK`: the wrapper takes the lock (`flock -n`) after its test-phase wait, before the GPU gate, and holds it until the tests end (exit 75 when another process holds it; a caller's inherited descriptor counts as taken). `tools/test_gpu.sh` passes `WW_GPU_LOCK` (default `/tmp/ds4-gpu-job.lock`) |

Tests converted:

- `test_turn_ttft.py` `test_real_run_requires_the_session_dir` (the incident test): `expect_blocked("docker")`; asserts the only call is `docker ps -q -f name=^white-whale$` and the last line is `production: DOWN`.
- `test_harness_restore.py` `StubRunTests` / `TurnTtftEndOfStep`, `test_warm_bracket.py` `RealPathSafetyTests`: markers, locks and state are the sandbox's (inherited); `WW_TEST_SANDBOX` is dropped because they drive `tools/ww down` against their own fake docker.
- `test_harness_measuring.py`: `scope_available()` no longer runs at import; `WrapperFreezeScope` runs only with `WW_TEST_REAL_SCOPES=1` (a person, outside a GPU session), with the real `PATH`.
- `test_prefix_grid.py` `test_real_run_requires_an_image`: sandbox environment; asserts no blocked call.
- `test_portability.py` `RestoreProduction`: `tools/ww up` / `down` against the fake docker, health probe on the stub engine.
- `test_ww_env.py` `run_gate`: a private `journalctl` stub.

New tests: `tests/test_sandbox.py` (10), `test_ww.py` `BuildImage` promote and sandbox refusals (3),
`test_harness_measuring.py` `test_gpu_suite_takes_the_gpu_job_lock`, `test_docs.py` `NoManualRoll`.

| Check | Result |
|---|---|
| `WW_TEST_SANDBOX=1 python3 -m unittest discover -s tests -p 'test_*.py'` | `Ran 507 tests`, `OK (skipped=21)`; `test sandbox: blocked-command log empty (8 expected calls)` |
| First full run, before the conversions | 27 failures, 1 error; the sandbox caught 2 restores that reached its `WW_RESTORE_CMD` deny stub and every `tools/ww down` the second belt refused |
| `bash -n` on the changed scripts; docs checks | Pass |

- Not run: no GPU, Docker, build or `tools/test_all.sh` cargo step; `WrapperFreezeScope` (opt-in).
- Also fixed: `tools/env_rename.py --check .` failed on line 210 of this note (a legacy-prefix name in the text); the
  line now carries the `ww-env: legacy` marker, its text unchanged.
- Open (Low, section 4): `gpus_free` on a failing `nvidia-smi`, `STEP=end` without `WW_BENCH_OUT`, the refused step's
  container check, `LATEST` as an inherited name, a SIGKILLed driver, the stale text in `deploy/tag-alias.sh` and the
  harness README. T3 holds only while the session holds the GPU lock: session scripts that only probe it between boots
  (`flock -n … true`) still leave a gap; they should hold it for the whole session.
