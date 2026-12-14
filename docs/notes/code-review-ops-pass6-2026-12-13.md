<!-- status: record
conclusion: Sixth read-only review of build, operations and harness tooling on main ea32e119 (CPU only, inside the test sandbox). The pass-5 fixes (test sandbox, second belt, T1 no manual roll, T2 promote, T3 test lock incl. the inherited descriptor) work as merged; the suite runs 507 tests OK with an empty blocked-command log. No test escape found at High or Medium. Next tier: 4 Medium (U1 lib.sh drivers boot without the GPU lock, U2 no session can hold the GPU lock across its boots, U3 a leaked WW_TEST_SANDBOX=1 stops production and refuses its restore, U4 rollback after a promote skips one image) and 7 Low.
link: code-review-ops-pass5-2026-12-13.md
-->
# Code review, sixth pass: build, operations and harness tooling (2026-12-13)

Sixth read-only review of the engine's build, operations and harness tooling, for whoever fixes the findings. It
checks the [pass-5](code-review-ops-pass5-2026-12-13.md) fixes (its section 7) as merged, then looks for remaining
sandbox escapes and the next tier. Nothing was changed outside this note.

| Item | Value |
|---|---|
| Revision | `origin/main` `ea32e119` (merge of `fix/ops-pass5`) |
| Scope | `tests/_sandbox.py`, `tests/test_sandbox.py` and the converted tests; the `WW_TEST_SANDBOX=1` refusals; `docs/testing.md` and `NoManualRoll`; `deploy/build-image.sh promote`; `WW_BUILD_TEST_LOCK` in `tools/ww_build.sh` and `tools/test_gpu.sh`; every absolute `/tmp/ww-*` and lock path in `tools/`, `deploy/` and `benchmarks/harness/` |
| Method | CPU only, every run inside the sandbox (`python3 -m unittest`, or a probe script that imports `tests/_sandbox.py` first). Probes used the tests' own fake `docker` fixtures, a scratch `WW_PROD_REPO` and private locks. No docker, `nvidia-smi`, systemd, port 8001, production checkout or real `/tmp/ww-*` path was touched |
| Probe scripts | Outside the repo (`/tmp/rv6/p/`), not committed: `probe_n1.py` (U1), `probe_n2.py` (U2), `probe_leak.py` (U3), `probe_rb.py` (U4), `t/test_escape.py` (sandbox verdict) |
| Severity | High: production or data at risk without an operator mistake. Medium: a realistic path to a wrong result, a stuck session or production down |

## 1. Checks run

| Command | Result |
|---|---|
| `WW_TEST_SANDBOX=1 python3 -m unittest discover -s tests -p 'test_*.py'` | `Ran 507 tests in 145.993s`, `OK (skipped=21)`; `test sandbox: blocked-command log empty (8 expected calls)` |
| `python3 -m unittest -v test_ww.BuildImage test_docs.NoManualRoll` | 8 tests OK, including `test_promote_retags_an_existing_image_only`, `test_promote_refusals`, `test_the_sandbox_refuses_every_real_build` |
| `python3 -m unittest -v test_harness_measuring.WrapperFreeze.test_gpu_suite_takes_the_gpu_job_lock` | OK (held lock: exit 75; free: held during the tests; `flock LOCK test_gpu.sh`: "held by the caller") |
| `python3 -m unittest -v test_sandbox test_turn_ttft` | All OK, including `test_real_run_requires_the_session_dir` |
| `t/test_escape.py`: an unexpected `docker ps`, an expected one, `nvidia-smi -L` in `setUpClass` | The unexpected call fails its test (`SandboxViolation`); the exit verdict lists both stray calls, rc 1 |
| Same probe: `bash -c 'PATH=/usr/bin:/bin; command -v docker'` | `/usr/bin/docker`: a PATH reset escapes the stubs. No such reset exists in `tools/`, `deploy/` or `benchmarks/harness/` (grep below) |
| Grep: absolute `/usr/bin/docker` and friends, `env -i`, `sudo`, `PATH=` resets, `command -p`, `docker.sock`, `pkill` / `killall` in `tools/`, `deploy/`, `benchmarks/harness/`, `tests/` | None outside comments and the `test_ww.py` sudo fixtures (which run a scratch `tools/ww` with a private `PATH`) |
| Grep: every `/tmp/ww-*` and lock default | All honour their hook: `ww_build.sh:89-92`, `lib.sh:94-95`, `:124`, `ww_measure.py:30`, `:34`, `:84`, `warm_bracket.sh:174`, `prefix_grid.sh:125`, `verify_rows.sh:39`, `prefix_share.sh:48`, `turn_ttft.sh:345`, `test_gpu.sh:216`. `test_all.sh:43` is a `mktemp` |
| `python3 -m pytest` | Not run: pytest is not installed on this host. Read: the verdict hooks `unittest.TestCase.run`, which pytest's unittest integration calls, and the exit check is an `atexit` handler, so both should apply; CI runs `unittest` only |

## 2. Pass-5 fixes

| Fix | Claim | Verified | Evidence |
|---|---|---|---|
| Deny stubs | `docker`, `nvidia-smi`, `systemctl`, `systemd-run`, `journalctl` first on `PATH`, log and exit 97 | Yes | `_sandbox.py:35`, `:43-48`, `:81-82`, `:238`; `test_the_deny_stubs_log_and_refuse` |
| Private paths | Markers, GPU and build locks, state, target, `WW_BUILD_SCOPE=0` | Yes | `_sandbox.py:113-126`; `test_the_settings_are_private` |
| Scratch `WW_PROD_REPO`, stub restore | `compose.yml` copy, deny-stub `tools/ww`, no `deploy/.env`; `WW_RESTORE_CMD` a deny stub | Yes | `_sandbox.py:83-89`, `:124-125` |
| Stub engine | Loopback server for `/health` and `/v1/models`; default URLs use it | Yes | `_sandbox.py:51-68`, `:106-109`; `tools/ww:134-135`, `ww_env.py:211`, `lib.sh:54`, `warm_bracket.sh:111`; `test_default_engine_urls_point_at_the_stub` |
| `env()` | Strips `SHELLOPTS`, `WW_*`, legacy names; re-applies settings; `ww=True` drops `WW_TEST_SANDBOX` | Yes | `_sandbox.py:141-152`; `test_env_strips_then_reapplies` |
| `expect_blocked` and the verdict | A test that reaches a stub fails unless declared; a stray call fails the run at exit | Yes | `_sandbox.py:155-161`, `:189-219`, `:222-234`; probe `t/test_escape.py` (section 1) |
| Static enforcement | First import of every module; a `sandbox:` comment on every sensitive subprocess call | Yes | `test_sandbox.py:90-116` |
| Second belt | `tools/ww up`, `down`, `switch-image`, `unpin`, `rollback` and `build-image.sh` (not `DRY_RUN=1`) refuse with exit 3 | Yes | `tools/ww:763-768`; `build-image.sh:46-49`; `test_tools_ww_refuses_to_change_production`, `test_the_sandbox_refuses_every_real_build` |
| Incident test | Only `docker ps -q -f name=^white-whale$`, from the deny stub | Yes | `test_turn_ttft.py:725-736` |
| T1 | The FlashInfer block builds `white-whale:<sha>` through the wrapper; GPU block `ww down` / `test_gpu.sh` / `ww up`; `NoManualRoll` | Yes | `docs/testing.md:151-153`, `:169-175`; `test_docs.py:72-94` |
| T2 | `LATEST=1 build-image.sh promote <image>`: existence check, both moving tags, revision label, no build; refusals; pin named | Yes | `build-image.sh:67-92`; the two promote tests |
| T3 | `WW_BUILD_TEST_LOCK` taken after the wait, before the gate, held through the tests; exit 75; inherited descriptor accepted | Yes | `ww_build.sh:141-157`, `:162`, `:596`; `test_gpu.sh:216`; `test_gpu_suite_takes_the_gpu_job_lock` |

## 3. New findings (next tier)

No test escapes the sandbox at High or Medium: every escape route found needs a PATH reset, a detached process that
outlives the run, or a partial run of a module without the import (section 5). Four Medium findings in the tooling:

| Id | Severity | Finding | File:line | Trigger |
|---|---|---|---|---|
| U1 | Medium | Eleven `lib.sh` drivers boot a harness engine without the GPU lock or a GPU check; the docs say every harness boot holds it | `lib.sh:303-318`; claim: `docs/testing.md:140`, `ww_build.sh:81-82`, `test_gpu.sh:196-197` | `decode.sh` (or `quality.sh`, `mixed.sh`, ...) started while `test_gpu.sh` runs its GPU tests |
| U2 | Medium | No session can hold the GPU lock across its boots: every lock-taking driver opens the file anew and `flock -n`s it | `warm_bracket.sh:174-175`, `prefix_grid.sh:125-126`, `verify_rows.sh:39-40`, `prefix_share.sh:48-49`, `turn_ttft.sh:345-347` | Following pass 5's open item ("hold it for the whole session"); `CHAIN=1` / `NO_RESTORE=1` sessions between steps |
| U3 | Medium | A leaked `WW_TEST_SANDBOX=1` lets a real driver stop production (docker fallback) and then refuses its restore | `lib.sh:276`, `:340`, `:343`, `:409`; `tools/ww:763-768` | `WW_TEST_SANDBOX=1` exported in a shell that later runs a harness driver |
| U4 | Medium | After a promote, `ww rollback` (no pin) selects the image before the one that ran, until the checkout's CHANGELOG marks the promoted image | `tools/ww:678-692`; `build-image.sh:67-92` | Promote, regression found, `tools/ww rollback` before the CHANGELOG row lands in the production checkout |

### U1. lib.sh drivers boot without the GPU lock

- **Evidence (read):**
  - `server_up` (`lib.sh:303-318`): `load_key`, `apply_env`, `require_ww_image`, `stop_production`, `compose down`,
    `compose up`. No `flock` and no `nvidia-smi` check.
  - Drivers that boot through it and take no lock: `agent_tail.sh`, `decode.sh`, `long_ctx.sh`,
    `confidence_trace_boot.sh`, `prompts.sh`, `mixed.sh`, `repro196.sh`, `quality.sh`, `perf_capture.sh`,
    `vllm_reference.sh`, `profile.sh`. Only `warm_bracket.sh`, `prefix_grid.sh`, `verify_rows.sh`,
    `prefix_share.sh` and `turn_ttft.sh` touch `WW_GPU_LOCK`.
  - The test wrapper reacts to a protocol line only before its lock (`ww_build.sh:595-597`); the tests then run
    unfrozen (`WW_BUILD_NO_FREEZE_TESTS=1`), so a driver that starts later is not seen.
- **Evidence (run, `probe_n1.py`):** the sandbox's GPU lock held by the probe (the GPU tests), `decode.sh x` with the
  test fixture's fake docker. Calls: `docker compose -p models … down`, then `docker compose -p white-whale-bench … up
  --no-build -d`. No `nvidia-smi` call, no lock refusal.
- **Failing scenario:** `tools/ww down; tools/test_gpu.sh` runs GPU tests on cards 1 and 2. Another agent starts
  `decode.sh`: it boots `white-whale-bench` on the same cards (OOM or Xid for either side); its exit trap then
  restores production onto the cards under test.
- **Bounded fix:** `server_up` takes `WW_GPU_LOCK` like `warm_bracket.sh` (accepting an inherited held descriptor, see
  U2) or runs the `test_gpu.sh --gpus-free` check before `stop_production`; correct the three "every harness boot
  holds" claims to the drivers that do.
- **Test to add:** `tests/test_harness_restore.py` `StubRunTests`: with the sandbox's GPU lock held, each driver above
  exits non-zero before any `compose up` and before `stop_production`.

### U2. No session can hold the GPU lock across its boots

- **Evidence (read):** `warm_bracket.sh:174-175` (`exec 9>"$lock"; flock -n 9 || die`) and the same pattern in
  `prefix_grid.sh`, `verify_rows.sh`, `prefix_share.sh` open a new descriptor. A lock the session already holds is
  held by another open file description, so `flock -n` fails. `turn_ttft.sh:345-347` (`wait_gpu_lock`) waits for the
  lock to be **free** before each boot, up to 120 s.
- **Evidence (run, `probe_n2.py`):** a parent holds the lock and passes the descriptor (`pass_fds`), as a session script
  holding it would. `warm_bracket.sh C X:WW_FAST_ATTN_V2=0 C`: rc 2, `warm_bracket: another GPU job holds …: one GPU
  job at a time`, no `compose up`.
- **Consequence:** pass 5 left T3's remaining gap to the sessions ("session scripts … should hold it for the whole
  session"), but a session that does so refuses its own boots. So between two steps of a `CHAIN=1` or
  `NO_RESTORE=1` session, cards are free, no protocol line exists and no lock is held: `test_gpu.sh` still enters
  the gap. The next step then refuses ("another GPU job holds", after `wait_gpu_lock`'s 120 s) or, through
  `STEP=end`, restores production onto the cards under test (`tools/ww up` takes no lock).
- **Bounded fix:** one shared helper (`lib.sh` or `tools/ww_env.sh`) used by every lock-taking driver: accept a held
  lock on an inherited descriptor, as `ww_build.sh:141-157` does, else `flock -n`. `turn_ttft.sh`'s
  `wait_gpu_lock` returns at once when the lock is inherited. Then the session-holds-the-lock rule can go into the
  harness README.
- **Test to add:** `tests/test_warm_bracket.py` `RealPathSafetyTests`: the lock held and inherited: the boot proceeds;
  held by an unrelated process: refused (today's behaviour).

### U3. A leaked WW_TEST_SANDBOX=1 stops production and refuses its restore

- **Evidence (read):** `production_env` keeps `WW_TEST_SANDBOX*` (`lib.sh:276`). `stop_production` runs `tools/ww down`
  with its output and status discarded (`lib.sh:340`, `|| true`), then stops and removes every production container
  with `docker` directly (`:343`). The restore calls `tools/ww up` (`:362-368`), which the second belt refuses with
  exit 3.
- **Evidence (run, `probe_leak.py`):** the test fixture's fake docker with production running, `STOP_PRODUCTION=1`,
  no `WW_RESTORE_CMD`, `WW_TEST_SANDBOX=1` in the environment, a failing harness boot. Result: rc 1; `docker stop -t
  240 white-whale` and `docker rm white-whale` ran; `restore.log`: ``ww: refused: `ww up` under WW_TEST_SANDBOX=1
  (the test sandbox, tests/_sandbox.py)``; `RESTORE-FAILED` written; last line `production: DOWN`.
- **The message:** stderr says `RESTORE FAILED: … (restore it by hand: …/tools/ww up)` (`lib.sh:409`), which is
  refused again in the same shell. The refusal names the variable but not the fix (unset it).
- **How it leaks:** `docs/testing.md:47` says `tools/test_all.sh` and CI set `WW_TEST_SANDBOX=1` "for the whole
  suite"; a person who exports it in a session shell to match, then runs a driver from that shell, hits this.
- **Bounded fix:** `stop_production` stops before its docker fallback when `tools/ww down` exits 3 (no stop without a
  restore path); a real driver refuses at start when `WW_TEST_SANDBOX=1` but `WW_TEST_SANDBOX_DIR` is not a live
  sandbox directory; the refusal text adds "unset WW_TEST_SANDBOX (set only by tests/_sandbox.py, tools/test_all.sh
  and CI)".
- **Test to add:** `tests/test_harness_restore.py`: `WW_TEST_SANDBOX=1` with production running and no sandbox
  directory: no `docker stop`, production still running, a one-line refusal.

### U4. Rollback after a promote skips one image

- **Evidence (read):** without a pin and without pin-file history, `rollback_target` takes the CHANGELOG row marked
  ``(= `latest`)`` and returns the row after it (`tools/ww:685-690`). `promote` moves `white-whale:latest` but records
  nothing (`build-image.sh:67-92`): no history line, no note of the image it replaced.
- **Evidence (run, `probe_rb.py`):** a scratch `tools/ww` with CHANGELOG rows `white-whale:aaa` (= `latest`) and
  `white-whale:bbb`, no pin. Production ran `aaa`; `ccc` was promoted; the row for `ccc` has not landed in the
  checkout. `rollback --dry-run` prints `white-whale:bbb (from CHANGELOG.md)`: one image too far back. It says nothing
  about the mismatch.
- **Failing scenario:** the operator promotes the session's image before pulling the session's merge (or rolls an
  image that has no CHANGELOG row yet), sees a regression and runs `tools/ww rollback`. Production goes to an image
  older than the one it ran, and an image older than the prompt-path epoch also needs the tier wipe.
- **Bounded fix:** `rollback_target` (no pin) resolves `white-whale:latest`'s image id and matches it against the
  CHANGELOG tags' ids. If none matches, it refuses with "white-whale:latest is not in CHANGELOG.md: use `ww
  switch-image TAG`". `promote` also prints the tag it replaced (the image id `white-whale:latest` named before) as the
  rollback target.
- **Test to add:** `tests/test_ww.py` rollback: fake docker with ids for `latest`, `aaa`, `bbb`; `latest` = a new id
  not in CHANGELOG: refused; `latest` = `aaa`'s id: `bbb`.

## 4. Noted (Low)

- **Inherited `WW_*` stay in `os.environ`:** `_sandbox.py:237` only overlays its settings; tests that copy
  `os.environ` (`test_harness_restore.py:128`, `test_warm_bracket.py:564`, `test_ww_env.py:88`) keep a developer's
  `WW_BUILD_TEST_LOCK`, `WW_BUILD_DOCKER`, `WW_ENV_FILE` or `WW_BASE`. Only `env()` strips them.
- **Inherited sandbox directory:** with `WW_TEST_SANDBOX_DIR` set to a leftover directory (a failed run keeps it),
  the run is not the owner (`_sandbox.py:96-111`): no stub server, no exit verdict.
- **Partial runs:** `python3 -m unittest test_new` of a module without `import _sandbox` runs with no sandbox; the
  static check fires only when `test_sandbox` runs too.
- **Detached processes:** a `setsid` child that outlives the run (the wrapper's watchdog, `ww_build.sh:529-532`; a
  held boot, `turn_ttft.sh:369`) loses the stubs when the exit handler removes the directory (`_sandbox.py:234`);
  its `PATH` then falls through to the real tools. No test leaves one today.
- **`NoManualRoll` patterns:** `test_docs.py:75-77` misses `docker image tag … white-whale:latest`, `docker buildx
  build -t white-whale:latest` and `~~~` fences.
- **Promote checks little:** it accepts an image with no revision label (`build-image.sh:78`) and sees a pin only in
  the invoking checkout's env files, so a run from a worktree without `deploy/.env` names no pin.
- **CI:** the stub server binds `127.0.0.1:0` (`_sandbox.py:107`): fine on GitHub runners. The suite step's
  `tee` pipeline fails correctly (`ci.yml:30`, `shell: bash` gives `-eo pipefail`).

## 5. Not checked

- No GPU, Docker, build or `tools/test_all.sh` cargo step; `WrapperFreezeScope` (opt-in) not run.
- `python3 -m pytest`: not installed (section 1).
- The production checkout and session AD's files were not opened.

## 6. Fixed (2026-12-13, branch `fix/ops-pass6`)

One mechanism per concern, in `lib.sh` (the lock primitive in `tools/ww_env.sh`, which `lib.sh` and
`tools/ww_build.sh` both source). Its one place: [harness README, GPU job lock](../../benchmarks/harness/README.md#gpu-job-lock).

| Finding | Change | Removed |
|---|---|---|
| U1 | `lib.sh` `gpu_lock_take` (on `tools/ww_env.sh` `ww_gpu_lock`): `server_up` and `stop_production` take `WW_GPU_LOCK` first, before the restore trap and before production is stopped, so all eleven `lib.sh`-booting drivers hold it. Held by an unrelated process: exit 75 with its pid and command name (never its arguments); the run stops nothing, takes no harness engine down and restores nothing. `restore_at_exit` starts production only while the run can hold the lock (`WW_GPU_LOCK_RESTORE_WAIT_S`, 120 s) | — |
| U2 | Reentrant: held already when a descriptor of the process names the file and holds it (`WW_GPU_LOCK_FD`, exported by the taker, or any inherited one), or when the owner recorded in the file (`pid=… comm=…`) is an ancestor that still has it open. `warm_bracket.sh`, `vllm_reference.sh`, `prefix_grid.sh`, `verify_rows.sh`, `prefix_share.sh` and `gate.sh` call `gpu_lock_take` at their start; `turn_ttft.sh` before each step that stops production. The T3 gate (`ww_build.sh` `test_lock`) uses the same call; `tools/ww_measure.py run` passes `WW_GPU_LOCK_FD` down | Per-driver `exec 9>…; flock -n 9` (four drivers); `turn_ttft.sh` `wait_gpu_lock`; the guards' private `guard.lock`; `ww_build.sh`'s own descriptor scan; `lib.sh`'s `ps`-based ancestor walk |
| U1 docs | The three "every harness boot holds it" claims (`docs/testing.md`, `ww_build.sh`, `test_gpu.sh`) now hold and name the reentrant rule. Also: harness README section and safety line, the `turn_ttft.sh` "GPU lock" paragraph, an AGENTS.md benchmarking rule (the session pattern), `CONFIGURATION.md` | — |
| U3 | `lib.sh` checks `WW_TEST_SANDBOX=1` first, at source time: without a live sandbox directory (`WW_TEST_SANDBOX_DIR` with `bin/` and `blocked.log`) the run refuses with exit 3 and one line that says to unset it. `stop_production` treats a `tools/ww down` refusal (exit 3) as fatal: no docker fallback, no restore. The `tools/ww` and `build-image.sh` refusals say "unset WW_TEST_SANDBOX to run for real" | `stop_production`'s `tools/ww down … \|\| true` |
| U4 | `LATEST=1 deploy/build-image.sh promote` records the image `white-whale:latest` named before (tag, id, promoted image and id, UTC time) in `deploy/.previous-latest` (gitignored; `DRY_RUN=1` prints it). Its pin warning says "production follows the pin, not latest". `tools/ww rollback` (no pin) prefers the record to the CHANGELOG guess while `white-whale:latest` still names the promoted image, takes newer pin-file history instead, and names its source; a stale record is ignored with a note | — |

New tests (13):

- `test_harness_restore.py` `GpuJobLock` (5):
  - each of the eleven drivers refuses while an unrelated process holds the lock: exit 75, the holder's pid and command name, no stop, no compose call, no restore;
  - a child driver with the inherited descriptor proceeds;
  - the session pattern runs a direct and a Python-launched driver (ancestor owner);
  - two unrelated drivers cannot both boot (the refused one leaves the other's engine up);
  - no driver opens the lock itself.
- `test_harness_restore.py` `LeakedSandboxFlag` (2): the reviewer's `probe_leak.py` for `decode.sh` and `warm_bracket.sh` (exit 3, one line, no stop, no `RESTORE-FAILED`); with a sandbox directory, the refused `tools/ww down` never falls back to docker.
- `test_warm_bracket.py` (1): an inherited lock counts as held. The held-lock refusal is now exit 75 and names the holder.
- `test_harness_measuring.py` (1): `ww_measure.py run` passes the descriptor down. `test_gpu_suite_takes_the_gpu_job_lock` also covers the test gate with `WW_GPU_LOCK_FD` and with a recorded ancestor owner.
- `test_ww.py` (4): promote records the replaced image (dry run); rollback uses the record (the reviewer's `aaa` / `ccc` / `bbb` scenario now selects `aaa`); a stale or pinned record is ignored; newer pin history wins.

| Check | Result |
|---|---|
| `WW_TEST_SANDBOX=1 python3 -m unittest discover -s tests -p 'test_*.py'` | `Ran 520 tests`, `OK (skipped=21)`; `test sandbox: blocked-command log empty (8 expected calls)` |
| `bash -n` on every harness script, `tools/ww_env.sh`, `ww_build.sh`, `test_gpu.sh`, `build-image.sh` | Pass |
| Docs checks, `tools/env_rename.py --check .` | Pass |

- Not run: no GPU, Docker, build or `tools/test_all.sh` cargo step. Session AD's production checkout runs the old
  drivers until this branch is merged and pulled there.
- `promote` writes the record into the checkout it runs from: run it from the production checkout, whose `tools/ww`
  reads it (`docs/operate.md` says so).
- A session script that opens the lock with `>` instead of `>>` empties a running holder's owner line; the README
  pattern uses `>>`.
