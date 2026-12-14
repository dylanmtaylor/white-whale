<!-- status: record
conclusion: Third read-only review of build, configuration, operations and tooling on main c6f94dd7 (CPU only). The pass-2 fixes N1-N8 do what their section 7 claims for the cases they name; no regression from the merge (Python suite 456 OK, 5 skipped; CI green). 5 new Medium findings, no High: (R1) on this workstation the production checkout always counts as dirty (agent worktrees under the untracked .claude/worktrees/), so a tag-less build never moves white-whale:latest and LATEST=1 refuses; the printed fallback, tools/ww switch-image, pins deploy/.env, which model-cli does not read, so the two production launchers diverge; (R2) harness_on_exit is skipped by an EXIT trap set after server_up, and aborted before the restore under set -e or an exiting ERR trap when HARNESS_BG_PIDS names a finished process; (R3) a turn_ttft.sh step that is refused before its EXIT trap (no WW_IMAGE, missing image, no key) cancels the pending idle restorer and restores nothing; (R4) the idle restorer boots production 30 min later whatever else runs on the inference GPUs; (R5) the unfrozen test phase starts in any gap between windows and runs through later ones (each window waits 30 s, then measures beside it), and test_gpu.sh's GPU-free check is taken before a compile that can wait up to 2 h.
link: code-review-ops-pass2-2026-12-13.md
-->
# Code review, third pass: build, configuration and operations (2026-12-13)

Third read-only review of the engine's build, configuration, operations and tooling, after the
[first](code-review-ops-2026-12-13.md) and [second](code-review-ops-pass2-2026-12-13.md) passes and the second pass's
fixes (its section 7). It is for whoever fixes the findings. Nothing was changed outside this note.

| Item | Value |
|---|---|
| Revision | `origin/main` `c6f94dd7` (the pass-2 fixes merged in `fd176308`, 27 files) |
| Scope | Pass-2 fixes N1–N8 and the doc drift, CI, the nvcc cache, the key helpers; the next tier named in the brief |
| Method | CPU only: Python suite, `bash -n`, stub-docker probes built on `tests/test_harness_restore.py`'s fixture, wrapper probes with temporary marker files and a stub `cargo`, `DRY_RUN=1` builds in a temporary clone. No GPU, no harness driver against Docker, no real build frozen or killed |
| Severity | High: production or data at risk without an operator mistake. Medium: a realistic path to a wrong result, a stuck session or production down |

## 1. Checks run

| Command | Result |
|---|---|
| `python3 -m unittest discover -s tests -p "test_*.py"` | `Ran 456 tests in 169.8s`, `OK (skipped=5)` |
| `gh run list` (ci, main) | `c6f94dd7` and `fd176308` `completed success`; CI log `Ran 456 tests`, `OK (skipped=5)`, `376 scripts checked` |
| `bash -n` on the 12 changed scripts (one file per call), `py_compile tools/ww` | clean |
| `tools/ww_build.sh --status` | no windows, no protocol drivers, no blockers, no builds, no orphans |
| `tools/ww_build.sh --dry-run cargo test --release --locked persist::tests -- --test-threads=1` | two command lines: the `--no-run` compile, then the `-tests` unit with the libtest arguments |
| `tools/ww_build.sh --dry-run /home/theo/llm/white-whale/deploy/build-image.sh host` from this worktree | `checkout: /home/theo/llm/white-whale` (N5 holds) |
| Probe P1: `turn_ttft.sh STEP=release CHAIN=1` (idle 2 s), then a step with `WW_IMAGE=` | second step rc 2 (`set WW_IMAGE`); idle log `a later step started; nothing to do`; 0 restores; production down (R3) |
| Probe P2: stub session scripts | `set -e` + a finished `HARNESS_BG_PIDS`: rc 1, 0 restores, no `production:` line. `set -E` + `trap '…; exit 3' ERR`: rc 3, 0 restores. `set -euo pipefail` alone: 1 restore, `production: up`. `trap … EXIT` after `server_up`: 0 restores (R2) |
| Probe: `trap '' INT TERM HUP`, then the idle restorer's `setsid nohup env … bash -c` | `SigIgn: 0000000000004007`; alive after SIGTERM and SIGHUP |
| Probe: two-phase `cargo test` (stub cargo, `WW_BUILD_SCOPE=0`, grace 3 s) | compile frozen in W1, thawed, done at 7.24 s; tests start at 7.76 s; W2 opens at 10.47 s: state `running … freeze=0`, tests not frozen (R5) |
| Probe: watchdog lifetime (scope mode, `sleep 3`, `true`, `false`) | one watchdog during the run; gone 1.8 s after the wrapper; no state file left |
| Probe: `DRY_RUN=1 deploy/build-image.sh host` in a temporary clone with `deploy/.env` | no worktree: `-t white-whale:c6f94dd -t white-whale:latest -t ds4-flash-rs:ww-env-latest`. With a linked worktree in `.claude/worktrees/`: `?? .claude/`, `white-whale:c6f94dd` only, "uncommitted changes or untracked files"; `LATEST=1` dies. From the linked worktree: `white-whale:c6f94dd` only, "not the production checkout" (R1) |
| `git check-ignore -v --no-index .claude/worktrees/x` | not ignored (only `**/.claude/settings.local.json`, global excludes) |

## 2. Pass-2 fixes

| Fix | Claim (pass 2, section 7) | Verified | Remaining gap |
|---|---|---|---|
| N1 | `install_restore_trap` arms and chains an earlier `EXIT` trap; `server_up` arms an unarmed script and refuses in an unarmed subshell | Yes: `lib.sh:284-293`, `:417-425`, `:450`. Suite cases pass; P2 `set -euo pipefail` restores once. A chained trap that sends a signal to `$$` hits the parent while it ignores INT/TERM/HUP (`:448`), so it cannot skip the restore | R2 (a later trap, `set -e` / ERR trap with background pids) |
| N2 | `CHAIN=1` holds production down and leaves an idle restorer; other steps restore at once | Yes: `turn_ttft.sh:279-295`, `:300-313`; suite cases pass | R3 (refused step), R4 (other runs), Low list (signals, race) |
| N3 | Under `sudo`, `~` / `$HOME` / `${HOME}` are the invoking user's; `ww up` refuses a missing bridge | Yes: `tools/ww_env.py:86-125`, `tools/ww_env.sh:70-90`, `tools/ww:226-243`, `:254-264`; `compose.yml:162` is the only `${HOME}` default and `compose_overrides` covers it | None |
| N4 | A tag-less build moves the moving tags only from a clean production checkout, or with `FORCE=1` | Yes in a clean clone (section 1); a linked worktree does not move them | R1: on this host the production checkout is never clean |
| N5 | The checkout comes from the command; `build-image.sh host` refuses another checkout's shared target | Yes: `tools/ww_build.sh:294-307` (dry run, section 1); backstop `deploy/build-image.sh:121-127` | None |
| N6 | A watchdog stops the build of a killed wrapper; `--status` lists orphans | Yes: `tools/ww_build.sh:225-237` (watchdog), `:469-475` (start), `:203-224` (orphans); the watchdog leaves within about 1 s of a normal exit (probe), holding the lock descriptors until then | Low list (state-file truncation race) |
| N7 | Ancestor windows are exempt; every wait is bounded by `WW_BUILD_MAX_WAIT_S` | Yes: `tools/ww_build.sh:147-173` (ancestors, `reason`), `:276-280` (bound); `--wait-windows` uses the same loop | None |
| N8 | `cargo test` runs as a frozen compile, then unfrozen tests; `test_all.sh` waits before its timed steps | Yes for the freeze (probe: `freeze=0`, not frozen); `src/prefix_persist_tests.rs` bounds 120 s | R5 (the test phase overlaps windows) |
| Doc drift | `test_gpu.sh` through the wrapper; README restore section; `docs/testing.md` | Yes: `tools/test_gpu.sh:188`; README lines 92–104 match the code | R5 (GPU check before the wrapper) |

## 3. New findings

| Id | Severity | Finding | File:line | Trigger |
|---|---|---|---|---|
| R1 | Medium | The production checkout on this host always counts as dirty, so the moving tags never move without `FORCE=1`; the printed fallback (`tools/ww switch-image`) pins only `deploy/.env`, which `model-cli` does not read | `deploy/build-image.sh:67`, `:80`, `:86-89`, `:140-149`; `tools/ww:516-552` | Any build from `/home/theo/llm/white-whale` while an agent worktree exists |
| R2 | Medium | `harness_on_exit` is replaced by an `EXIT` trap set after `server_up`, and aborted before the restore under `set -e` or an exiting `ERR` trap when `HARNESS_BG_PIDS` names a finished process | `benchmarks/harness/lib.sh:452`, `:284-293`, `:422` | `server_up …; trap 'save_log x' EXIT`; a `set -e` script with a sampler |
| R3 | Medium | A `turn_ttft.sh` step refused before its `EXIT` trap rewrites `<out>/last-step`, which cancels the idle restorer, and restores nothing | `benchmarks/harness/turn_ttft.sh:231-240`, `:401`, `:305-306` | The next step from a new shell without `WW_IMAGE` |
| R4 | Medium | The idle restorer applies the restore rule after 30 min whatever runs on the inference GPUs; only its own session's held boot stops it | `benchmarks/harness/turn_ttft.sh:308`, `lib.sh:365`, `tools/ww:235-276` | Session A abandoned after a `CHAIN=1` step; session B measures 30 min later |
| R5 | Medium | The unfrozen test phase starts in any gap between windows and runs through later ones; each later window waits 30 s, then measures beside it. `test_gpu.sh` checks the GPUs before a compile that can wait up to 2 h | `tools/ww_build.sh:533-537`, `lib.sh:121-140`, `tools/test_gpu.sh:168`, `:188` | `test_all.sh` or `test_gpu.sh` beside a GPU session |

### R1. The latest tag rule never fires on this workstation

- **Evidence (verified):**
  - Agent worktrees live in `/home/theo/llm/white-whale/.claude/worktrees/` (this review runs in one). `.claude/worktrees/`
    is not ignored (`git check-ignore`, section 1), so `git status --porcelain` in the production checkout prints
    `?? .claude/` and `deploy/build-image.sh:67` sets `clean=0`.
  - Temporary clone with `deploy/.env` and one linked worktree under `.claude/worktrees/`: the tag-less dry run tags
    `white-whale:c6f94dd` only ("uncommitted changes or untracked files"); `LATEST=1` dies; without the worktree the
    same clone moves `white-whale:latest` and the alias.
  - The build prints `tools/ww switch-image white-whale:<sha>` as the way to run it (`:140-144`). That writes
    `WW_TP2_IMAGE` to `deploy/.env` (`tools/ww:516-532`). `model-cli switch white-whale` runs
    `${WW_TP2_IMAGE:-white-whale:latest}` from `~/llm/models/.env` (`docs/workstation.md` line 45), which does not read
    `deploy/.env`. `warn_if_overridden` (`tools/ww:535-541`) checks only the opposite direction.
- **Failing scenario:** the operator promotes a new image from the production checkout. The moving tags stay, and the
  hint leads to `switch-image`. From then on `tools/ww up` (and every harness restore, `WW_RESTORE_CMD` default) starts
  the new image, while `model-cli switch white-whale` starts the old `latest`. The other ways out, `FORCE=1` or a manual
  `docker tag` / `deploy/tag-alias.sh`, skip the dirty check that N4 added.
- **Bounded fix:**
  - Judge cleanliness with `git status --porcelain --ignore-submodules -- . ':!.claude/worktrees'`, or add
    `/.claude/worktrees/` to `.gitignore`.
  - On a host whose bridge file sets the image, make `switch-image` write the bridged file (or warn that
    `deploy/.env` is not what `model-cli` reads).
  - Document the promotion of an existing `white-whale:<sha>` build: `deploy/tag-alias.sh white-whale:<sha>
    white-whale:latest ds4-flash-rs:ww-env-latest`.
- **Test to add:** `tests/test_ww.py` `BuildImage`: a production clone with a linked worktree in `.claude/worktrees/`
  moves the moving tags in a tag-less dry run.

### R2. The restore trap can still be skipped by the script

- **Evidence (verified, probe P2):**
  - `lib.sh:452`: `[ -z "${HARNESS_BG_PIDS:-}" ] || kill $HARNESS_BG_PIDS 2>/dev/null`. A finished pid makes `kill`
    fail. As the last command of an `||` list it triggers `errexit` and an `ERR` trap, inside the `EXIT` handler.
    The handler stops there: no engine down, no restore, no `production:` line.
  - `HARNESS_BG_PIDS` is the documented way to hand background pids to the trap (`lib.sh:403`; `decode.sh:12` kills its
    sampler itself first, so a `set -e` copy of that pattern fails).
  - `install_restore_trap` runs once. `HARNESS_RESTORE_ARMED=1` stays set when a later `trap … EXIT` replaces
    `harness_on_exit`, and `server_up` never checks the trap again (`:285`). The README chains only an earlier trap
    (lines 94–95).
- **Failing scenario:** a session script boots with `server_up`, then installs `trap 'save_log run' EXIT`. Or it runs
  under `set -e` and lists a finished sampler in `HARNESS_BG_PIDS`. The run ends and production stays down: the
  session T failure.
- **Bounded fix:** start `harness_on_exit` with `set +eE; trap - ERR`, and end the `kill` line with `|| true`. In
  `server_up`, re-arm when `trap -p EXIT` is no longer `harness_on_exit` (chain the new body as `install_restore_trap`
  does).
- **Test to add:** the four P2 stub scripts in `tests/test_harness_restore.py` restore once and print `production: up`.

### R3. A refused step cancels the idle restorer

- **Evidence (verified, probe P1):** `turn_ttft.sh:231` writes `<out>/last-step` before the checks at `:232-240`
  (`FAULT`, `WW_IMAGE`, `docker`, the image, `require_ww_image`, `load_key`). Each check exits before
  `trap on_exit EXIT` (`:401`). The restorer compares tokens only (`:305-306`) and exits.
- **Failing scenario:** a `CHAIN=1 STEP=guard` succeeds; the agent's next step runs from a new shell without
  `WW_IMAGE` (or after the image was pruned). The step dies with exit 2, the restorer logs "a later step started", and
  production stays down with no timer. The refused step prints no `production:` line.
- **Bounded fix:** write `last-step` after `trap on_exit EXIT` (the step then applies the end-of-step rule on any
  exit), or keep the early write and let `die` restart the idle restorer when no held boot runs.
- **Test to add:** `TurnTtftEndOfStep`: P1 restores within the idle time.

### R4. The idle restorer ignores other runs on the GPUs

- **Evidence (verified by reading):**
  - The restorer skips only when its own session's `HELD` boot runs (`turn_ttft.sh:308`).
  - `restore_at_exit` checks only whether production runs (`lib.sh:365`), and `tools/ww up` checks no other
    container on the inference GPUs (`tools/ww:235-276`).
  - The restorer takes neither the GPU lock (`WW_GPU_LOCK`) nor a timed window into account.
- **Failing scenario:** session A ends its last step with `CHAIN=1` and is abandoned. Session B (another `<out>`)
  boots `white-whale-bench` and measures. 30 min after A's step, A's restorer runs `tools/ww up`. Production does not
  fit beside B's engine. With `restart: always` it reloads the pack in a loop, which loads disk, host RAM and the
  GPUs during B's windows. B's numbers are wrong, and the 2026-12-09 oomd case (two engines' host memory) comes
  within reach.
- **Bounded fix:** before restoring, the restorer skips (and retries later) while a harness container
  (`white-whale-bench`, `dsv41-flash-exl3`) runs, the GPU lock is held, or `/tmp/ww-measuring-protocol` has a live
  line.
- **Test to add:** with `run.white-whale-bench` present in the stub state, the restorer does not restore and logs
  why.

### R5. The unfrozen test phase overlaps later windows

- **Evidence:**
  - Verified (probe, section 1): after the compile, `wait_until_clear 0` (`tools/ww_build.sh:536`) starts the tests at
    the first poll with no window open. There is no thaw grace, and the protocol marker is not checked, so a gap
    between two windows of a running session counts.
  - Verified: the test phase's state is `running … freeze=0`. `measure_wait_builds` (`lib.sh:121-140`) and
    `ww_measure.py` (line 96) count it as an unfrozen build, wait `WW_MEASURE_ACK_S` (30 s), then measure anyway. Every
    later window of the session pays this.
  - The harness README says builds "never compete with a measurement" (line 174).
  - Verified: `tools/test_gpu.sh:168` checks that the inference GPUs are free and then `exec`s the wrapper (`:188`).
    The compile can wait or freeze up to `WW_BUILD_MAX_WAIT_S` (7200 s). A wait happens only while a session holds a
    window, that is while a harness engine holds the GPUs, and the GPU tests then start in that session's next gap.
- **Failing scenario:**
  - `test_all.sh` beside a warm-bracket session: the test phase starts between two arm phases. The next windows each
    stall 30 s and then run beside a CPU test suite on 24 build CPUs.
  - Or `test_gpu.sh` starts while production is stopped, a session boots during its compile, and the GPU suite
    starts on cards that hold the session's engine.
- **Bounded fix:**
  - The test phase starts only when no live protocol line and no blocking container exists (no session at all), after
    the thaw grace.
  - `test_gpu.sh` repeats its GPU check in the test phase (a wrapper hook, or `--wait-windows` before a second check
    and an `exec` of the compiled test binary).
- **Test to add:** `tests/test_harness_measuring.py`: with a live protocol line and no window, the test phase does
  not start until the line is gone.

## 4. Writes outside `/tmp`, the repo, `~/.cache` and the tier

| Writer | Location | Note |
|---|---|---|
| `tools/ww_env.sh` `auth_header_file` | `$XDG_RUNTIME_DIR/ww-auth.*` (`/run/user/<uid>`) | Private 0700 tmpfs; `/tmp` only when unset |
| `tools/ww_build.sh` | `systemctl --user set-property --runtime ww-build.slice` | User manager runtime state, gone at logout |
| `tools/ww switch-image` / `rollback` | `deploy/.env` | Inside the repo |
| `sudo tools/ww_build.sh` | `/root/.cache/white-whale-target`, `/root/.cache/white-whale-nvcc` | `$HOME` is root's; N3's invoking-home rule does not cover the wrapper (Low) |

Nothing else writes outside the four places: state, logs and markers go to `/tmp`; the target and nvcc cache go to
`~/.cache`; the idle restorer writes to `<out>`.

## 5. Noted (Low)

- **Restorer signals:** `on_exit` sets `trap '' INT TERM HUP` before `start_idle_restorer`, so the restorer and its
  `sleep` ignore them (`SigIgn` 0x4007). `kill $(cat idle-restore.pid)` does nothing; the test tearDown's
  `killpg(…, 15)` leaves restorers sleeping (up to 100 s).
- **Restorer race:** a step that starts between the restorer's token check and its `compose up` can stop production
  before the restorer starts it (about 1–2 s on each side).
- **Restorer and reboot:** the restorer does not survive a reboot. Production was removed by `ww down`, so it stays
  down after the reboot (the same as any stopped production).
- **State-file truncation:** `set_state` rewrites the file with `>`. `orphans()` in another wrapper can read it empty,
  treat it as an orphan and `rm` a live wrapper's state file. Until the next `set_state`, the handshake and the
  watchdog miss that build.
- **Postcheck under `set -e`:** `production_postcheck`'s `st=$(…)` fails a `set -e` / pipefail script when
  `tools/ww status` or its parser fails, after the restore; the `production:` line is lost.
- **Ancestor exemption:** a `ww_measure.py run L -- script` window around a script that builds in the background and
  measures in the same window lets the build run unfrozen in it (by design, N7).
- **Pass-2 Lows:** still open (cross-user markers, pid reuse, tests writing real markers, `KEEP=1` blocking builds,
  handshake gap, nvcc cache trust, untracked kernels in the revision label, root-owned tier parents, `KEEP=0`,
  release-ref split, `WW_STRICT_ENV` not in `compose.yml`).

## 6. Not checked

- No cargo build, GPU test or harness driver against Docker; no real build frozen, killed or orphaned.
- The main checkout's `git status` was not run (the worktree guard refuses commands against it); R1 rests on the
  `.claude/worktrees/` layout and the ignore rules, reproduced in a temporary clone.

## 7. Fixed (2026-12-13, branch `fix/ops-pass3`)

Rule for this round: remove a mechanism rather than add a guard where both close the finding.

| Finding | Change | Removed | Tests |
|---|---|---|---|
| R1 | `.gitignore` ignores `/.claude/` (agent tooling), so `git status --porcelain` in `deploy/build-image.sh` no longer sees agent worktrees (ignored paths never counted). `tools/ww switch-image` / `rollback` also write `WW_TP2_IMAGE` into the env file `deploy/.env` bridges (`WW_ENV_FILE`) and say so; without a bridge they say that only `tools/ww` and the harness restore follow the pin | — | `tests/test_ww.py`: a production clone with the real `.gitignore` and a linked worktree in `.claude/worktrees/` moves `white-whale:latest` and the alias in a tag-less dry run; the bridge is pinned (key line kept, never printed); no-bridge and missing-bridge messages |
| R2 | `harness_on_exit` starts with `set +eEu` and `trap - ERR`; the `kill` of `HARNESS_BG_PIDS` ends in `\|\| true`. `harness_at_exit CMD` adds cleanup after arming. In the shell that ran `install_restore_trap` (`HARNESS_RESTORE_PID`), a `trap BODY EXIT` goes through a `trap` function that routes the body to that cleanup instead of replacing the handler; subshells and other signals reach the builtin. INT / TERM / HUP stay `exit 130`, which runs the handler that can no longer be replaced | — | `tests/test_harness_restore.py`: a trap set after `server_up` (plus a subshell trap and `harness_at_exit`), `set -euo pipefail` with a finished pid, an `ERR` trap that exits with a finished pid: one restore each and `production: up` last; all three fail on `460cafb2` |
| R3, R4 | `CHAIN=1` is an explicit opt-out like `NO_RESTORE=1`: production stays down until the next step without `CHAIN=1` or `tools/ww up`; the last line is `production: DOWN (CHAIN=1)`. Every check that can refuse a step (`WW_IMAGE`, image, key, a used `BOOT=` name, the pick) runs before `stop_production` (new `boot_check`) | The detached idle restorer, `<out>/last-step`, `<out>/idle-restore.*` and `WW_TURN_IDLE_RESTORE_S` | `TurnTtftEndOfStep`: `CHAIN=1` leaves production down with no restorer, the next step restores; three refused steps stop nothing and write no `last-step` |
| R5 | The unfrozen test phase of `cargo test` starts only when no GPU session is in progress: no window, no live protocol driver (a gap between windows does not count), no pre-protocol session; bounded by `WW_BUILD_MAX_WAIT_S`. A session that starts during the tests is still only logged. `tools/test_gpu.sh` compiles first (`--no-run --message-format=json`), then runs each test target (`--lib`, `--test NAME`) through the wrapper right after its GPU check, so the check follows the compile and repeats between targets (not between the tests of one binary: they share one process) | The GPU check before the compile | `tests/test_harness_measuring.py`: a live protocol line holds the test phase until it goes, and the wait is bounded; `test_gpu.sh` with stub `cargo` / `nvidia-smi`: GPUs busy at the start, free after the compile (the first target runs), busy again before the second (refused, exit 1) |

Checks run for the fix: `bash -n` on the changed scripts; `python3 -m unittest discover -s tests -p "test_*.py"`; the docs
checks (`check_links.py`, `check_names.py`, `gen_configuration.py --check`, `gen_notes_index.py --check`). No GPU, no
cargo build.
