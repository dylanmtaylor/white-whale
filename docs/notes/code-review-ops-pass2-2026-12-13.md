<!-- status: record
conclusion: Second read-only review of build, configuration, operations and tests on main ff5bfeef (CPU only). First-pass fixes H2, M6, M9, M10, M13 hold for the cases they name; M5's host-side check (F1) is still open. 8 new Medium findings, no High: (N1) server_up's restore fallback never fires in a harness driver and is skipped by any EXIT trap, so session scripts that follow the key convention stop production without a restore; (N2) turn_ttft.sh leaves production down after a guard, cold or seed step with nothing that restores it; (N3) `sudo tools/ww up` loses the WW_ENV_FILE bridge (no key: open server) and moves the prefix tier under /root; (N4) a tag-less build-image.sh moves production's white-whale:latest from any checkout, dirty included; (N5) the wrapper's source guard keys on the caller's directory, not the checkout it builds; (N6) a SIGKILLed wrapper orphans its build (frozen forever or unmonitored, target lock released); (N7) a build started inside its own caller's timed window waits forever; (N8) freezing a test run turns wall-clock timeouts into spurious failures. Python suite 428 OK (5 skipped); CI green on main.
link: code-review-ops-2026-12-13.md
-->
# Code review, second pass: build, configuration and operations (2026-12-13)

Second read-only review of the engine's build, configuration, operations and tests, after the first pass
([code review](code-review-ops-2026-12-13.md)) and today's fixes. It is for whoever fixes the findings. Nothing was
changed outside this note.

| Item | Value |
|---|---|
| Revision | `origin/main` `ff5bfeef` |
| Scope | Harness restore trap (`install_restore_trap`, `KEEP`), base compose defaults, `tools/ww up` tier handling, `deploy/build-image.sh` tag rule and `CARGO_TARGET_DIR`, CI and the release gate, pack-dependent test skips, `tools/ww_build.sh` + `lib.sh` windows + `tools/ww_measure.py`, the shared target directory, the nvcc cache, strict env parsing at boot, the key helpers, the AGENTS.md session conventions |
| Method | Reading, stub runs of the harness (the `tests/test_harness_restore.py` fixtures), `--dry-run` / `DRY_RUN=1`, the Python suite, `gh` read-only queries. No cargo build, no GPU, no harness driver against Docker |
| Evidence labels | **verified**: confirmed by reading or running; **suspected**: inferred, not reproduced |

## 1. Commands run

| Command | Result |
|---|---|
| `python3 -m unittest discover -s tests -p 'test_*.py'` | `Ran 428 tests in 101.5s`, `OK (skipped=5)` |
| `gh run list` (ci, main) | `ci main ff5bfeef push completed success`; CI log: `Ran 428 tests`, `OK (skipped=5)`, `376 scripts checked`, ww-top tests pass |
| `gh api repos/<action>/commits/<sha>` for the 9 pinned actions | All 9 SHAs exist. The tags in the comments match except `attest-build-provenance` (`# v2`; `v2` now points at `96b4a1ef`, the pin is an older v2 commit) |
| Stub run: a session script with `trap auth_cleanup EXIT`, then `server_up` (failing boot) | rc 1, 0 restores, production stays down (N1) |
| Stub run: a driver in `benchmarks/harness/` without `install_restore_trap` | rc 1, 0 restores (N1) |
| `tools/ww` resolution with `HOME=/root` and `deploy/.env` = `WW_ENV_FILE=~/llm/models/.env` | bridge `/root/llm/models/.env`, env files: `deploy/.env` only, tier `/root/.cache/ds4-flash-rs/prefix`, no key (N3) |
| `DRY_RUN=1 deploy/build-image.sh host` in a dirty worktree without `deploy/.env` | a warning, then `-t white-whale:ff5bfee -t white-whale:latest -t ds4-flash-rs:ww-env-latest` (N4) |
| `tools/ww_build.sh --dry-run /home/theo/llm/white-whale/deploy/build-image.sh host` from this worktree | `checkout:` is this worktree, not the checkout the script builds (N5) |
| `tools/ww_build.sh --dry-run cargo build` with a window line for the calling shell's pid | `now: measuring: session s window L (pid <caller>)`; the real run waits in that state with no limit (N7) |
| Poll of `/tmp/ww-measuring*` during `test_harness_restore`, `test_warm_bracket`, `test_turn_ttft`, `test_prefix_grid` | 60+ live protocol lines from test drivers in the host's real file (Low list) |
| Workstation selection | `deploy/.env` has only `WW_ENV_FILE`; no `WW_TP2_IMAGE` there or in the bridged file; `white-whale:latest` = `white-whale:a6c6072` (production follows `latest`) |

## 2. First-pass fixes

| Finding | Claim | Verified | Remaining gap |
|---|---|---|---|
| H2 | Every driver that stops production installs a restore trap | Yes for the 11 `install_restore_trap` drivers and the 7 own-handler drivers: each installs it before the first `server_up` / `stop_production` (static test), and failed-boot, signal, `NO_RESTORE`, `KEEP`, nested (`gate.sh`) and subshell runs pass. Ctrl-C during boot is deferred at most one `sleep 5`, then the trap restores. A second Ctrl-C during the restore is ignored (documented). No driver uses `set -e`; nothing stops production before its trap | N1 (the `server_up` fallback), N2 (`turn_ttft.sh` intermediate steps) |
| M6 | Base compose defaults `WW_TP2_ASYNC_PEER` to `0` | Yes: `compose.yml:67` `${WW_TP2_ASYNC_PEER:-0}`; profile, `override.yml` and `production.env` agree | None |
| M9 | Unusable tier fails the boot; `ww up` prepares it for the run ids | Yes: `PrefixCache::new` runs inside `Model::open` before `Runtime::open` (`src/model.rs:1595` vs `:1602`), so the failure comes before the weights load and `restart: always` loops in seconds, not minutes. As root `ww up` chowns the new leaf to `WW_RUN_UID:WW_RUN_GID` (`tools/ww:212-215`); as a user it warns | N3 (root resolves `~` and `$HOME` to `/root`); parents created as root stay root-owned (Low) |
| M10 | A build never retags a pinned `WW_TP2_IMAGE` | Yes for a pin in `deploy/.env`: the tag becomes `white-whale:<sha7>`; a non-moving pin is never in `names`; rebuilding the pinned name needs `FORCE=1` when `git diff` is dirty | N4 (the workstation follows `latest`, so nothing protects it); a pin that lives only in the `WW_ENV_FILE` bridge is invisible to the script (it reads `deploy/.env` alone) |
| M13 | CI runs the suites and gates the release | Yes: `ci.yml` runs on push, pull request and `workflow_call`; `release-image.yml` `publish` `needs: tests` (ci.yml on the release ref). `permissions: contents: read` workflow-wide; `publish` alone has write scopes. No `pull_request_target`; fork PRs get a read-only token and no secret is used. The dispatch input reaches shell steps through `env:` only (no expression injection). Pack tests are `cfg_attr(not(ww_pack), ignore)` (2 sites) | The engine crate's `cargo test` is not in CI (documented); the tag can move between the `tests` and `publish` checkouts (Low) |
| M5 | Typos are reported | Engine side yes (warning; `WW_STRICT_ENV=1` fatal) | Still open: no host-side check (F1) in `tools/ww` or `apply_env`; compose drops unknown names, so the engine never sees a `deploy/.env` typo. `WW_STRICT_ENV` itself is not in `compose.yml`, so it cannot be turned on through the deployment (Low) |

## 3. New findings

| Id | Severity | Finding | File:line | Trigger |
|---|---|---|---|---|
| N1 | Medium | `server_up` installs the restore trap only when no `EXIT` trap exists: never true in a harness driver (`lib.sh` sets `measure_clear`), and false in a session script with any trap, including the `auth_cleanup` one the key convention asks for | `benchmarks/harness/lib.sh:165`, `:278`, `:195` | A session script: `load_key; auth_header_file; trap auth_cleanup EXIT; server_up ...` |
| N2 | Medium | `turn_ttft.sh` restores only at `STEP=end` or on failure; after a successful `guard`, `cold` or `seed` step no hold is pending and production stays down until someone runs another step | `benchmarks/harness/turn_ttft.sh:262`, `:408-419` | A session abandoned after a guard or cold step |
| N3 | Medium | `ww` expands `~` and `$HOME` with the caller's home: under `sudo` the bridged env file (key, tier path) is silently dropped and `ww up` starts an open server on `0.0.0.0` with a new tier under `/root` | `tools/ww_env.py:94`, `tools/ww:85`, `:122`, `:227` | `sudo tools/ww up` on the workstation |
| N4 | Medium | A tag-less `deploy/build-image.sh` moves `white-whale:latest` while production follows it, from any checkout, with uncommitted changes only warned about; the next restore or `ww up` runs the unqualified build | `deploy/build-image.sh:53-61`, `:70` | `$B deploy/build-image.sh host` in an agent worktree |
| N5 | Medium | The wrapper's source guard keys on the caller's directory, not on the checkout the command builds, so "reuse (same checkout)" can hand another checkout's artefacts to `build-image.sh` | `tools/ww_build.sh:142`, `:196` | `tools/ww_build.sh /other/checkout/deploy/build-image.sh host`, `cargo --manifest-path` |
| N6 | Medium | A wrapper killed with SIGKILL orphans its build: frozen forever (memory kept) or running unmonitored through every window, with the target lock released | `tools/ww_build.sh:295`, `:252`, `lib.sh:127` | systemd-oomd kills the terminal scope (as on 2026-12-09) |
| N7 | Medium | A build started inside a timed window of one of its own ancestors waits forever: the wrapper exempts only the inverse case (`build=`), and the wait has no limit | `tools/ww_build.sh:113-118`, `:263-277` | `python3 tools/ww_measure.py run L -- bash phase.sh`, where `phase.sh` builds |
| N8 | Medium | Freezing a test command turns wall-clock timeouts into failures after the thaw | `tools/ww_build.sh` header (`bash tools/test_all.sh` example), `src/prefix_persist_tests.rs:46`, `:81`; `tests/test_harness_restore.py` `timeout=180` | `test_all.sh` through the wrapper while a session opens a window |

### N1. The `server_up` restore fallback misses session scripts

- **Evidence (verified):**
  - `lib.sh:163-165`: a script in `benchmarks/harness/` that sources `lib.sh` gets `trap measure_clear EXIT`.
  - `lib.sh:278`: `if [ "$BASH_SUBSHELL" = 0 ] && [ -z "$(trap -p EXIT)" ]; then install_restore_trap; fi`. For a
    harness driver the trap is never empty, so the fallback is dead code there.
  - For a session script outside the harness directory, any `EXIT` trap disables it. `lib.sh:195` and the README
    "Key handling" table tell drivers to put `auth_cleanup` in their `EXIT` trap.
  - Stub runs: both cases end with rc 1, 0 restores and production down (section 1). Real session scripts do call
    `server_up` after sourcing `lib.sh` (`benchmarks/results/agents/session-f-20261210/scripts/b.sh:28`).
  - The README trap table says "`server_up` installs it itself in a script that set no `EXIT` trap", which reads as a
    safety net it is not.
- **Failing scenario:** a session script follows the key convention, then boots through `server_up`, and the boot
  fails or the script is interrupted. Production stays down: the session T failure through a new entry point.
- **Bounded fix:** `install_restore_trap` sets `HARNESS_RESTORE_ARMED=1`, and the own-handler drivers set it too.
  `server_up` refuses to stop production unless it is set (or installs the trap and chains a previous trap by
  saving `trap -p EXIT` into `harness_on_exit`).
- **Test to add:** in `tests/test_harness_restore.py`, the two stub drivers of section 1 must restore once and end
  with `production: up` (or fail before stopping production).

### N2. `turn_ttft.sh` intermediate steps leave production down

- **Evidence (verified):** `on_exit` restores only when `STEP=end` or `rc != 0` (`turn_ttft.sh:262`). `guard` runs
  `warm_bracket.sh` with `NO_RESTORE=1` and returns (`:408-419`); `cold` and `seed` boot a held engine and release it
  in the same step. Only `STEP=boot` leaves a hold whose expiry (`RESTORE_IF_EXPIRED=1`, `HOLD_MAX_S`) restores
  production. The README documents the expiry for abandoned holds only.
- **Failing scenario:** an agent runs `STEP=guard` (or `cold`) and its session ends: context limit, crash, or a long
  analysis. Production stays down with no timer; the step's last line `production: DOWN` is the only sign.
- **Bounded fix:** a successful step that leaves no held boot starts a detached idle restorer
  (`WW_TURN_IDLE_RESTORE_S`, default 1800): it sleeps, then runs `restore_at_exit` unless a later step touched
  `$OUT/last-step` or holds a boot. Every step touches that file at its start.
- **Test to add:** a `test_turn_ttft.py` stub run: `STEP=guard` with a failing guard stub and
  `WW_TURN_IDLE_RESTORE_S=1`; production must be restored within a few seconds, and not when another step started.

### N3. `sudo tools/ww up` loses the key and moves the tier

- **Evidence (verified):**
  - `ww_env.bridge_file` expands the `WW_ENV_FILE` line with `os.path.expanduser` (`tools/ww_env.py:94`);
    `ww.env_files` drops files that do not exist (`tools/ww:85`), silently.
  - The `WW_HOST_PREFIX_DIR` default expands `$HOME` the same way (`tools/ww:122`).
  - `cmd_up` refuses only when no env file at all exists (`tools/ww:227`); `deploy/.env` exists, so it goes on.
  - Run with `HOME=/root` (what `sudo` sets) against `deploy/.env` = `WW_ENV_FILE=~/llm/models/.env`: env files
    `deploy/.env` only, tier `/root/.cache/ds4-flash-rs/prefix`, no key (section 1).
  - M9's fix chowns the tier to the run ids when `ww` runs as root, so root is a supported way to run `ww up`.
- **Failing scenario:** on the workstation the key lives in the bridged file. `sudo tools/ww up` starts the engine
  with no key on `0.0.0.0` (host networking; L15 of the first pass), the workstation's other bridged settings are
  gone, and the prefix tier is a new empty directory, so every context restores cold.
- **Bounded fix:**
  - `ww` fails when a `WW_ENV_FILE` line names a missing file ("bridge file not found").
  - Under `SUDO_USER`, expand `~` and `$HOME` with that user's home (`pwd.getpwnam`), or refuse to run as root
    unless `WW_ALLOW_ROOT=1`.
  - `ww up` refuses an open server when `deploy/.env` (or the bridge) names a key variable with an empty value.
- **Test to add:** `tests/test_ww.py`: a temporary `deploy/.env` with a `WW_ENV_FILE` line to a missing file makes
  `ww up --dry-run` (or `ww env`) fail; with `SUDO_USER` set, the tier default expands to that user's home.

### N4. A tag-less build moves production's tag

- **Evidence (verified):**
  - `deploy/build-image.sh:53-61`: with `WW_TP2_IMAGE` unset in `deploy/.env` (the workstation, section 1),
    `follows_latest=1` and `LATEST=1`, so the build tags `white-whale:latest` and the alias.
  - A dirty checkout only warns (`:70`). `DRY_RUN=1` in a dirty worktree without `deploy/.env` printed
    `-t white-whale:ff5bfee -t white-whale:latest -t ds4-flash-rs:ww-env-latest`.
  - M10's rationale ("retagging it would put an unqualified build under the name production ... trust") applies to
    `white-whale:latest` in the same way; the fix covered pinned selections only.
- **Failing scenario:** an agent builds a candidate with the script's default form. `white-whale:latest` now names
  the candidate; the session's end-of-run restore (`tools/ww up`) or any container recreate runs it as production,
  unqualified. The CHANGELOG still names the previous image.
- **Bounded fix:** a tag-less build tags `white-whale:<sha7>` only; moving the moving tags needs `LATEST=1` (the
  promotion step), and `LATEST=1` from a dirty checkout needs `FORCE=1`. Read `WW_TP2_IMAGE` through
  `ww_env.sh` (bridge included) so a pin in the bridged file is seen.
- **Test to add:** `tests/test_ww.py` `BuildImage`: no `deploy/.env`, no tag, `DRY_RUN=1`: the `docker build`
  line has no `white-whale:latest`; with `LATEST=1` and a dirty tree it fails without `FORCE=1`.

### N5. The source guard keys on the wrong checkout

- **Evidence (verified):**
  - `CHECKOUT=$(git rev-parse --show-toplevel 2>/dev/null || pwd)` (`tools/ww_build.sh:142`) is the caller's
    directory. `guard_decision` compares it with `.ww-source` (`:196`) and the wrapper records it.
  - `deploy/build-image.sh` changes to its own repository root, and `cargo --manifest-path` builds another tree.
  - `--dry-run` of `/home/theo/llm/white-whale/deploy/build-image.sh host` from this worktree reports this worktree as
    the checkout.
- **Failing scenario:** checkout A builds through the wrapper (record A). Then, from A's directory,
  `tools/ww_build.sh /path/B/deploy/build-image.sh host`: the guard says "reuse (same checkout)", no `clean -p` runs,
  and cargo in B finds A's newer artefacts fresh (the hazard the wrapper header describes). B's image ships A's
  binary under B's revision label.
- **Bounded fix:** derive the checkout from the command: the repository of a script path argument, or the
  `--manifest-path` directory, else the working directory. As a backstop, `build-image.sh` refuses to copy from a
  shared `CARGO_TARGET_DIR` whose `.ww-source` path is not its own root.
- **Test to add:** `tests/test_harness_measuring.py` (wrapper section): two temporary git checkouts; the dry run of
  `ww_build.sh <B>/deploy/build-image.sh` from A reports checkout B and a `clean` decision.

### N6. A killed wrapper orphans its build

- **Evidence:**
  - Verified: the build runs in its own scope in `ww-build.slice` and its own session (`setsid ... 8>&- 9>&- &`,
    `tools/ww_build.sh:295`); the target-directory and old locks live only in the wrapper's descriptors.
  - Verified: the state file names the wrapper's pid; `measure_wait_builds` (`lib.sh:127`), `ww_measure.wait_builds`
    and `--status` skip a dead pid, and the `EXIT` trap that removes the file (`:252`) does not run on SIGKILL.
  - Suspected (not reproduced): systemd-oomd kills the terminal's cgroup, which holds the wrapper but not the scope.
- **Failing scenario:** the wrapper dies while the build is frozen: the scope stays frozen with up to 32 GiB charged,
  invisible to `--status`. Or it dies while the build runs: the build continues through later windows (no one
  freezes it, the handshake ignores it), and a second wrapper may take the target lock and `clean -p` under it.
- **Bounded fix:** run the monitor inside the scope (the wrapper `exec`s `systemd-run --scope` on itself and
  monitors a child), or start a `PartOf=`/`BindsTo=` link so the scope stops with the wrapper. Record the scope
  unit in the state file; `--status` and the next wrapper thaw and stop orphan `ww-build-*` scopes whose wrapper
  pid is dead.
- **Test to add:** with `WW_BUILD_SCOPE=0`, start a wrapper on `sleep 30`, `kill -9` it, run a second wrapper: it
  reports and stops the orphan process group before it starts.

### N7. A build inside its own caller's window waits forever

- **Evidence (verified):** `reason()` (`tools/ww_build.sh:113-118`) reports any live window line, including one
  whose pid is the wrapper's own ancestor. The exemption covers only lines with `build=<this wrapper>` (a harness
  run inside a build). The wait loop (`:263-277`) has no limit. The dry run with a window held by the calling shell
  shows `now: measuring: ... (pid <caller>)`.
- **Failing scenario:** a session script wraps a phase in `python3 tools/ww_measure.py run L -- bash phase.sh` and
  `phase.sh` builds the next image through the wrapper. Both wait on each other until someone kills one. The same
  happens to a build started during a `HOLD=1` hold with `HOLD_MEASURE=1` if the session waits for that build
  before releasing the hold.
- **Bounded fix:** when the window's pid is an ancestor of the wrapper (walk `ppid`), fail at once with exit 2 and
  "build inside the timed window <label>: move the build outside the window". Add `WW_BUILD_MAX_WAIT_S` (default
  unset) for callers that prefer a bounded wait.
- **Test to add:** `tests/test_harness_measuring.py`: `ww_measure.py run L -- tools/ww_build.sh true` with
  temporary marker files exits 2 within seconds.

### N8. Frozen test runs fail on their own timeouts

- **Evidence:**
  - Verified: the wrapper freezes any command, tests included; its header shows
    `tools/ww_build.sh bash tools/test_all.sh --quick`, and `test_all.sh` runs every cargo step through it.
  - Verified: tests with wall-clock limits: `rx.recv_timeout(Duration::from_secs(10)).unwrap()`
    (`src/prefix_persist_tests.rs:46`, `:81`), `api::live::tests::snapshot_cost` (first pass), Python
    `subprocess.run(..., timeout=180)` and a 60 s deadline in `tests/test_harness_restore.py`.
  - Suspected (not reproduced): the freezer stops the threads but not `CLOCK_MONOTONIC`, so a waiter whose deadline
    passed while frozen can time out before the sender runs after the thaw.
- **Failing scenario:** `test_all.sh` runs beside a GPU session; a window freezes the cargo test for 3 minutes in the
  middle of a persist test. After the thaw the test fails, and the promotion check reports a regression that does
  not exist.
- **Bounded fix:** the wrapper writes its freeze count to the state file and prints `frozen N times` at the end;
  `test_all.sh` reruns a failed step once when the wrapper froze during it and marks it `PASS (rerun after freeze)`.
  Alternatively `WW_BUILD_FREEZE=wait` for test commands: they never start inside a window and are not frozen once
  started (only short CPU checks).
- **Test to add:** a `tests/test_harness_measuring.py` stub: a wrapped command that fails once after a freeze is
  rerun by `test_all.sh`'s step helper and reported as a rerun.

## 4. Docs sample (10 claims)

| Claim | Where | Code | Holds |
|---|---|---|---|
| Builds run capped at 24 GiB high / 32 GiB max, nice 10, CPUs 12–23, 36–47, the slice caps all builds together | AGENTS.md "Build and test" | `tools/ww_build.sh` defaults, `set-property` on the slice | Yes |
| The wrapper thaws 10 s after the last window | harness README "Builds beside a GPU session" | `GRACE=${WW_BUILD_THAW_GRACE_S:-10}` | Yes |
| Every cargo build on the workstation goes through the wrapper | AGENTS.md | `tools/test_gpu.sh:185` runs a bare `exec cargo test` (no cap, no freeze) | **No** |
| `server_up` installs the restore trap in a script that set no `EXIT` trap | harness README, restore table | Dead in the harness directory (N1) | **No** |
| `auth_header_file` writes a 0600 file in a private `mktemp -d` under `$XDG_RUNTIME_DIR` | harness README "Key handling" | `tools/ww_env.sh:102-106` | Yes |
| `mock_engine.py --key` takes `env:NAME` or `file:PATH` | harness README "Key handling" | `mock_engine.py:369-381` | Yes |
| "102 `#[ignore]` attributes" | docs/testing.md "Ignored tests" | 131 `#[ignore` sites (2 of them `cfg_attr(not(ww_pack), ...)`); first pass counted 128 | **No** |
| `tests/nvcc_cache.rs` has 9 tests | docs/testing.md | 9 `#[test]` | Yes |
| Tag rules of `build-image.sh` (default, pinned, explicit, `FORCE`) | docs/setup.md "Build the image" | `deploy/build-image.sh:53-68` | Yes (consequence: N4) |
| `WW_NVCC_*` read sites `build.rs:52`, `:54`, `:55` | CONFIGURATION.md | same lines | Yes |

## 5. Noted (Low)

- **Cross-user markers:** `/tmp/ww-measuring*.lock` is created by the first user; with `fs.protected_regular = 2`
  (this host) another user (root included) cannot open it. `lib.sh` then skips the marker with one stderr line
  (an unmarked window); `ww_measure.py` raises `PermissionError` and the driver crashes.
- **Pid reuse:** a SIGKILLed driver's line counts again if its pid is reused (`pid_max` 4194304, so rare); no start
  time is recorded.
- **Tests write real markers:** `test_harness_restore`, `test_warm_bracket`, `test_turn_ttft` and `test_prefix_grid`
  run drivers without `WW_MEASURING_*` set, so their protocol lines land in the host's `/tmp/ww-measuring-protocol`
  (60+ lines seen) and can lift the pre-protocol wait while an older-checkout session runs.
- **`KEEP=1` blocks builds:** the kept `white-whale-bench` has no live protocol line, so every build waits until it
  goes down.
- **Handshake gap:** a wrapper in `waiting` state that decided to start just before a window opened runs `clean -p`
  and the first poll interval (2 s) inside the window; `measure_begin` saw it as `waiting` and did not wait.
- **nvcc cache trust:** a hit is accepted on the ELF magic alone; there is no digest of the object. Acceptable
  because the cache sits in the user's 0700 `~/.cache`, entries are written atomically with `sync_all`, and the key
  covers every input; a corrupted entry survives `cargo clean` and needs `WW_NVCC_CACHE=` or removal. A sidecar
  SHA-256 checked on hit would close it cheaply. The toolchain identity hashes the `cc1plus` path, not its bytes.
- **Untracked kernels:** `build.rs` compiles every `native/*.cu`; `build-image.sh` judges cleanliness with
  `git diff --quiet HEAD`, which ignores untracked files, so an untracked kernel builds under a "clean" revision label
  (the wrapper's `source_key` counts untracked files).
- **`ww up` as root:** parent directories of a new tier are created root-owned; only the leaf is chowned.
- **`KEEP=0`:** drivers test `[ -n "${KEEP:-}" ]` (0 counts as set), `harness_on_exit` tests `!= 0`; the end result
  is the same (engine down).
- **Release ref:** `tests` and `publish` check out the tag separately; a moved tag publishes untested code (needs
  write access). `attest-build-provenance` comment says `v2` for an older v2 commit.
- **`WW_STRICT_ENV`:** not listed in `compose.yml`, so the deployment cannot enable it.

## 6. Not checked

- No cargo build or engine test run (the GPU host's `test_all.sh` is the reference); no harness driver against
  Docker; no freeze of a real build.
- systemd-oomd's kill scope for the wrapper (N6) and the freezer's clock behaviour (N8) are inferred.

## 7. Fixed (2026-12-13, branch `fix/ops-pass2`)

The eight Medium findings and the three doc-drift items, on `origin/main` `b1f0ab80`. The Low items stay open
(section 5).

### N1 fixed

- `install_restore_trap` sets `HARNESS_RESTORE_ARMED` and chains an existing `EXIT` trap: it runs first, in a
  subshell, with the run's status in `$?`. lib.sh's own `measure_clear` trap is dropped (`restore_at_exit` clears).
- `server_up` installs the trap whenever the script has not armed it; in an unarmed subshell it refuses before
  stopping production. The six own-handler drivers set `HARNESS_RESTORE_ARMED=1` beside their `trap`.
- Tests (`tests/test_harness_restore.py`):
  - `trap auth_cleanup EXIT; server_up` restores once and removes the header file;
  - a script in the harness directory (lib.sh's `measure_clear` trap) restores;
  - a chained trap that calls `exit` cannot skip the restore;
  - the unarmed subshell refuses and production stays up; the own-handler drivers are armed.

### N2 fixed

- `turn_ttft.sh` end-of-step rule (its header and the harness README):
  - a held boot runs: production stays down (the hold's expiry restores it);
  - `CHAIN=1`, step succeeded, no held boot: down, and a detached idle restorer applies the restore rule after
    `WW_TURN_IDLE_RESTORE_S` (1800 s) unless `<out>/last-step` changed;
  - every other step: the restore rule at once.
- Tests (`TurnTtftEndOfStep`): `STEP=release` restores; `CHAIN=1` with 1 s restores through the idle restorer; a
  later step cancels it; the dry run states the rule.

### N3 fixed

- `ww_env.invoking_home` / `expand_home` and `_ww_invoking_home` (`ww_env.sh`): under `sudo` (`SUDO_USER` set, not
  root) `~`, `$HOME` and `${HOME}` are that user's home from the password database.
- `ww up` refuses when the bridged env file is missing (`ww env` warns). Under sudo it passes the resolved tier to
  compose (`compose_overrides`), whose own `${HOME}` default would be root's.
- Tests (`tests/test_ww.py`):
  - a missing bridge (deploy/.env line or environment) refuses before compose;
  - `HOME=<tmp> SUDO_USER=<current user>`: the bridge and the tier default resolve to the user's home in `ww env`,
    `ww up`, `ww_env_files` and `compose_overrides`; `SUDO_USER=root` keeps HOME.

### N4 fixed

- A tag-less `deploy/build-image.sh` moves the moving tags only from a clean checkout (no change, no untracked file)
  that is the production checkout (`WW_PROD_REPO`, else one with `deploy/.env`), or with `FORCE=1`. Otherwise it tags
  `white-whale:<sha7>` and prints the reason and the switch command.
- `LATEST=1` from a dirty checkout needs `FORCE=1`; `LATEST=0` never moves. Build names, the pin and `WW_PROD_REPO`
  are read from the bridged file too (`ww_env_files`, now safe under `set -e`).
- Tests (`BuildImage` dry runs): the production checkout moves; no `deploy/.env`, another `WW_PROD_REPO` and an
  untracked kernel (also with `FORCE=1`) do not; `LATEST=1` dirty fails; a pin in the bridged file counts.
  `test_names.ImageTags` updated.

### N5 fixed

- `tools/ww_build.sh` takes the checkout from the command: `--manifest-path`, else the repository of the first `*.sh`
  argument, else the working directory.
- Backstop: `build-image.sh host` refuses a shared `CARGO_TARGET_DIR` whose `.ww-source` names another checkout.
- Tests: a dry run from checkout A of B's `build-image.sh` and of `cargo --manifest-path B/...` reports B and
  `clean (last build from A)`; the backstop refuses, and copies when the record is its own.

### N6 fixed

- A watchdog per wrapper (own session; in scope mode its own scope) holds the lock descriptors and waits for the
  wrapper. When the wrapper dies with its state file still there, it thaws and stops the build (SIGTERM, SIGKILL
  after 10 s) and logs to `WW_BUILD_STATE_DIR.orphans.log`.
- The state file records unit, process group and scope mode; `--status` lists orphans, the next wrapper stops them.
- Tests: `kill -9` of the wrapper while the build runs and while it is frozen, in both scope modes: the build stops
  within 10 s, the state file is gone, the log names the watchdog. A planted orphan record is listed and stopped.

### N7 fixed

- Windows held by an ancestor of the wrapper neither delay nor freeze the build (logged once). Windows of the same
  session are not exempt: a background benchmark started from the same shell is a real measurement.
- Every wait ends after `WW_BUILD_MAX_WAIT_S` (default 7200 s, 0 = no limit) with exit 2 and the reason.
- Tests: `ww_measure.py run phase -- tools/ww_build.sh ...` runs at once and logs the own window; a foreign window
  with `WW_BUILD_MAX_WAIT_S=1` exits 2; `--wait-windows` waits and is bounded the same way.

### N8 fixed

- `cargo test` without `--no-run` runs in two phases (`WW_BUILD_NO_FREEZE_TESTS=1`, default): `cargo test --no-run`
  as a freezable build, then the tests unfrozen once no window is open.
- `tools/test_all.sh` waits (`--wait-windows`) before its Python and harness-mock steps and warns when run inside
  the wrapper; the wrapper header no longer suggests wrapping it.
- `src/prefix_persist_tests.rs`: the wall-clock bounds are 120 s instead of 10 s (timing bounds only).
- Tests: with a stub cargo, the test phase waits for a window that opened at the end of the compile, and a later
  window does not freeze it; the compile line carries `--no-run` without the libtest arguments;
  `WW_BUILD_NO_FREEZE_TESTS=0`, `--no-run` and `cargo build` stay one phase.

### Doc drift fixed

- `tools/test_gpu.sh` runs its `cargo test` through the wrapper (static test in `tests/test_harness_measuring.py`).
- The harness README's restore section describes the new `server_up` rule and the `turn_ttft.sh` end-of-step table.
- `docs/testing.md` no longer states the total `#[ignore]` count (133 sites on `b1f0ab80`, 2 of them `cfg_attr`);
  the per-reason table is dated 2026-12-09.

### Results

| Check | Result |
|---|---|
| `python3 -m unittest discover -s tests -p 'test_*.py'` | `Ran 456 tests`, `OK (skipped=5)` |
| `tools/ww_build.sh cargo test --release --locked persist::tests` (scope mode) | compile phase, then the tests in their own unfrozen scope; 3 passed |
| `bash -n` on the changed scripts; the four docs checks; `env_rename.py --check` | clean |
| Not run | GPU tests, harness drivers against Docker, a real systemd-oomd kill |
