<!-- status: record
conclusion: Eighth read-only review of build, operations and harness tooling on main 17aef9dd (CPU only, inside the test sandbox). The pass-7 fixes V1-V5 work as merged: the GPU lock decides from the kernel's table (in practice always its fd-scan branch, since /proc/locks names the exited flock child), a wiped owner line breaks nothing, the refusal names live holders, an orphaned white-whale-bench goes down before the restore (also on turn_ttft.sh's dead-hold release, run with the wait shortened), the watchdog drops every inherited descriptor and ends when the engine is gone, white-whale:previous is moved by every path that moves latest and rollback reads it first, clear_mode3_hang.sh holds the lock for the whole run with one restore. The suite runs 531 tests OK with an empty blocked-command log. Next tier, 4 Medium, no High: W1 keep_previous moves the tag before the move it records (a LATEST=1 build that fails leaves previous = latest; `promote white-whale:previous` is a silent no-op that loses the previous image's tag), W2 white-whale:previous records latest's history, not production's (promote while pinned, unpin, rollback selects the regressed image), W3 the vram_sampler and poller helpers keep the lock descriptor (a driver killed by pid leaves the lock held by a `while true` loop), W4 `tools/ww up`, the manual restore every failure message names, starts production beside a running harness engine. Low findings omitted on request.
link: code-review-ops-pass7-2026-12-13.md
-->
# Code review, eighth pass: build, operations and harness tooling (2026-12-13)

Eighth read-only review of the engine's build, operations and harness tooling, for whoever fixes the findings. It
checks the [pass-7](code-review-ops-pass7-2026-12-13.md) fixes (its section 6) as merged, claim by claim, then hunts
the next tier: the kernel-table lock rule, descriptor leaks of background helpers, the `white-whale:previous` tag
under repeated moves, and every path that can start production beside another GPU job. Nothing was changed outside
this note and the notes index.

| Item | Value |
|---|---|
| Revision | `origin/main` `17aef9dd` (merge of `fix/ops-pass7`) |
| Scope | `tools/ww_env.sh` `ww_gpu_lock`, `ww_gpu_lock_holders`, `ww_close_inherited_fds`; `lib.sh` `gpu_lock_take`, `_restore_at_exit`, `harness_on_exit`, `vram_sampler`; `turn_ttft.sh` `release`, `take_gpu`, `boot`, `on_exit`; `hang/hang_watchdog.sh`; `confidence_trace_boot.sh`, `warm_bracket.sh`, `decode.sh`, `vllm_reference.sh`, `verify_rows.sh`, `clear_mode3_hang.sh` and the r3-kernels copies; `tools/ww_build.sh` `test_lock`, `tools/test_gpu.sh`; `deploy/build-image.sh` `keep_previous`, `promote`; `tools/ww` `up`, `rollback`; the tests behind them |
| Method | CPU only, every run inside the sandbox (`python3 -m unittest`, or a probe that imports `tests/_sandbox.py` first). Probes used the restore tests' fake `docker`, a stateful fake `docker` (tags in a JSON file) for the image scenarios, scratch checkout copies for `tools/ww` and `build-image.sh` (`DRY_RUN=1`, its tag lines replayed onto the state), private lock files under `/tmp/rv8/`, a stub `nvidia-smi`. No docker, `nvidia-smi`, systemd, port 8001, GPU, production checkout, real `/tmp/ww-*` or lock path, or `models/.env` was touched; the running GPU session's lock file was never opened |
| Probe scripts | Outside the repo (`/tmp/rv8/`), not committed: `probe_locks.sh` (V1), `probe_release.py` (V2), `probe_closefds.sh` (V3), `probe_promote.py` (V4, W1, W2), `probe_sampler.py` (W3), `probe_ww_up.py` (W4), `run_tests.sh` (the suite) |
| Severity | High: production or data at risk without an operator mistake. Medium: a realistic path to a wrong result, a stuck session or production down. Only High and Medium are reported (the brief); Low findings are left out |

## 1. Checks run

| Command | Result |
|---|---|
| `WW_TEST_SANDBOX=1 python3 -m unittest discover -s tests -p 'test_*.py'` | `Ran 531 tests in 160.942s`, `OK (skipped=21)`; `test sandbox: blocked-command log empty (9 expected calls)` |
| `python3 -m unittest -v test_harness_restore.GpuJobLock test_harness_restore.TurnTtftEndOfStep test_harness_restore.StaticTrapTests test_harness_hang.WatchdogStubTests test_ww.Images test_ww.BuildImage` | `Ran 52 tests in 30.482s`, `OK`; blocked-command log empty |
| `probe_locks.sh` 1: the README pattern (`exec 9>>FILE; flock 9`) on a private file, then `/proc/locks` | The row names the exited `flock` child, not the holder (`acquirer alive=no`); `ww_gpu_lock_holders` names the holder through its fd scan (V1) |
| `probe_locks.sh` 2-3: a second process blocked in `flock -w` on its own descriptor | Listed as a holder beside the real one, with its `flock` child; the refusal names all three (`held by pid N (sleep), pid M (flock)`). A blocked waiter has no children, so no decision changes (V1) |
| `probe_locks.sh` 4: a child whose parent merely opened the lock file (no lock) runs `ww_gpu_lock` | `how=inherited`: step 1 takes the lock through the parent's descriptor; the parent holds it after the child exits. No such open exists in the tooling (grep below) |
| `probe_locks.sh` 5: `_ww_lock_acquirer` matches the inode number only | The table had no other row ending in this inode; a row on another device with the same number would be taken for the acquirer (not staged: inode numbers cannot be chosen) |
| `probe_release.py`: `turn_ttft.sh STEP=release` with `HELD`, no `DONE`, `white-whale-bench` running, production down (the 10 min wait shortened to 0.4 s in a scratch copy) | `hold did not finish`, `taking the held engine ... down`, the bench's `compose down` ran, `session.server.log.gz` saved, `HELD` removed, one restore, `production: up`, never beside the bench (V2) |
| `probe_closefds.sh`: `ww_close_inherited_fds` from a script run by a relative path through a symlinked directory, with an inherited log (fd 3) and a held lock (fd 9), stdout and stderr redirected | fds 3, 4 and 9 closed, 255 (the script) kept, stdout and stderr intact, the caller still holds the lock, `WW_GPU_LOCK_FD` unset (V3) |
| `probe_promote.py` S4 / S5: promote B then C, rollback; promote the image `previous` already names | Rollback selects B; `previous` and `latest` swap (V4). S1-S3 are W1 and W2 |
| `probe_sampler.py`: a `lib.sh` driver takes the lock, starts `vram_sampler ... &` (`decode.sh:12`), dies by SIGKILL | The lock stays held; `ww_gpu_lock_holders` names the sampler (`bash`) and its `sleep`; a new job exits 75 naming them (W3) |
| `probe_ww_up.py`: `tools/ww up` against a fake docker whose `ps` shows `white-whale-bench` running | `compose ... up` ran; docker was never asked about `white-whale-bench` (W4) |
| Grep: `exec 9>` (truncating) in every tracked `*.sh` | Only `ww_build.sh:525` (`>>`, the legacy build lock): the eight committed session scripts open the GPU lock with `>>` (V1) |
| Grep: `& NAME=$!` helpers in `benchmarks/harness/`, `tools/` | `decode.sh:12` and `vllm_reference.sh:98` (`vram_sampler`), `verify_rows.sh:126` (`poller`), the two watchdog starts, `turn_ttft.sh:378` (the hold), `warm_bracket.sh:154` (mock), two python clients (`profile.sh:18`, `perf_capture.sh:15`), `vllm_nsys_arm.sh:23`; only the watchdog closes its descriptors (W3) |
| Grep: `.previous-latest`, `previous_latest` outside the dated notes; `restore_production` outside `lib.sh`; `ww_gpu_lock` / `gpu_lock_take` callers | None; none (the `turn_ttft.sh:219` echo and comments only); every caller is a host-side script (`lib.sh`, `ww_build.sh`, the session drivers): nothing reads `/proc/locks` from a container, so pid namespaces do not enter |
| Host facts (read-only) | Kernel `7.0.0-44-generic`; `/tmp` is ext4 on device `259:4` (`103:04`), not tmpfs; `pid_max` 4194304; `flock` from util-linux 2.42.2; `/proc/locks` had 22 `FLOCK` rows, one with a dead acquirer on `/tmp`'s device (the live session's lock, by its device; not opened) |
| Read: `clear_mode3_hang.sh:112-120` and the r3-kernels `arm.sh:89` | Each `arm.sh` copy's `server_up` arms its own restore trap (no `WW_RESTORE_OWNER` from the outer script), so production is restored after every arm and stopped again by the next: a time cost under the lock, not a safety gap (below Medium) |
| Read: `ww_build.sh:555` `setsid "${CMD[@]}" 8>&- 9>&-` | A session's lock descriptor (fd 10 or higher from `ww_gpu_lock` step 3) reaches the build or test process; it ends with that process, so the lock is bounded by the build (no finding) |
| Read: `hang_watchdog.sh:89` | An empty `docker ps` output (a transient daemon error) ends the watchdog as "gone": one lost capture, no lock or production effect (below Medium) |

## 2. Pass-7 fixes

| Fix | Claim | Verified | Evidence |
|---|---|---|---|
| V1 | `ww_gpu_lock` decides the ancestor rule from the kernel's table: the `FLOCK` acquirer of the file's inode, or, once it is gone, the live processes with the file open (the caller and its children left out) | Yes, with a note | `ww_env.sh:169-171`, `:180-197`, `:214-216`; `test_a_stale_owner_line_never_admits_a_boot_beside_another_holder`, `test_a_siblings_truncating_open_does_not_break_the_sessions_drivers`, `test_a_child_driver_with_the_inherited_descriptor_proceeds`. Note: `flock(1)` on a descriptor records its own, exiting pid (`probe_locks.sh` 1; the live table shows the same), so the fd-scan branch (`:187-195`) decides every time and also lists blocked waiters. Sound: a waiter blocked in `flock` has no children |
| V1 | The owner line is informational only; the refusal names the live holders (pid and command name) and survives a wiped line | Yes | `ww_env.sh:143-144`, `:220`, `:224-227`; `test_the_refusal_names_a_live_holder_when_the_acquirer_is_gone`; `probe_locks.sh` 3 |
| V1 | The eight committed session scripts open the lock with `>>` | Yes | Grep (section 1): no truncating `exec 9>` on the GPU lock anywhere |
| V2 | `_restore_at_exit`, holding the lock and set to restore, takes a running `white-whale-bench` down first; one that stays up ends `production: DOWN`, `RESTORE-FAILED` | Yes | `lib.sh:462-472`; `test_an_orphaned_harness_engine_goes_down_before_the_restore`, `test_an_orphan_that_stays_up_leaves_production_down_with_the_reason` |
| V2 | `turn_ttft.sh release()`: no `DONE` within 10 min and the engine still running: log saved, engine down | Yes | `turn_ttft.sh:326-333`; `probe_release.py` (the path the fixer read but did not run) |
| V3 | `hang_watchdog.sh` closes every inherited descriptor first and ends with exit 0 once `docker ps` no longer lists `$SVC`, without a `HANG-<label>` line | Yes | `hang_watchdog.sh:32`, `:89`; `ww_env.sh:230-240`; `test_the_watchdog_drops_the_inherited_lock_and_ends_when_the_engine_is_gone`; `probe_closefds.sh` |
| V3 | `confidence_trace_boot.sh` registers the watchdog in `HARNESS_BG_PIDS`; the success-path `kill` is gone | Yes | `confidence_trace_boot.sh:104`; `lib.sh:567`; `test_confidence_trace_boot_registers_its_watchdog_for_the_exit_trap` |
| V4 | Every move of `white-whale:latest` (`promote`, `LATEST=1 host`, `LATEST=1 source`) first runs `keep_previous`; skipped when `latest` already names the promoted image or does not exist | Yes, with W1 and W2 | `build-image.sh:77-89`, `:103`, `:133`; `test_a_latest_1_build_keeps_the_previous_image_first`, `test_promote_keeps_the_image_it_replaces_as_white_whale_previous`; `probe_promote.py` S4 / S5 |
| V4 | `rollback`: pinned, the pin file's history; following `latest`, `white-whale:previous` (a stable tag, `white-whale:<sha>` first; ignored with a note when it equals `latest`; a refusal when it has no other tag); else the CHANGELOG | Yes | `tools/ww:681-725`; the four `Images` tests; `probe_promote.py` S2 (the note), S4 |
| V4 | `promote` warns outside the production checkout (no `deploy/.env`, a linked worktree); the file record is gone everywhere | Yes | `build-image.sh:116-124`; `test_promote_warns_outside_the_production_checkout`; grep (section 1) |
| V5 | `clear_mode3_hang.sh` sources `lib.sh` in its own shell and takes the lock for the whole run before the trap and any arm; the rewrite drops the copy's `restore_production` line; the trap is the one restore | Yes | `clear_mode3_hang.sh:72-74`, `:112-120`; `test_clear_mode3_hang_holds_the_lock_and_its_copy_never_restores_itself`. The per-arm restores of `arm.sh` remain (section 1, below Medium) |

## 3. New findings (next tier)

Nothing at High. Four Medium:

| Id | Severity | Finding | File:line | Trigger |
|---|---|---|---|---|
| W1 | Medium | `keep_previous` moves `white-whale:previous` before the move it records has happened, and `promote` tags its source by name afterwards: a failed `LATEST=1` build leaves `previous = latest` (the real previous image loses its tag); `promote white-whale:previous` is a no-op roll with a success message | `build-image.sh:96-98`, `:103-104`, `:133`, `:149`, `:174` | A `LATEST=1` build that fails or reproduces the same image; a rollback attempted as `LATEST=1 deploy/build-image.sh promote white-whale:previous` |
| W2 | Medium | `white-whale:previous` records `latest`'s history, not production's: a promote while pinned keeps the image `latest` named, and after `switch-image latest` a `rollback` selects it, the image production never ran since the regression | `build-image.sh:77-89`, `:110-114`; `tools/ww:709-718` | Promote, regression, `rollback` (pin), fix, promote again, `switch-image latest`, regression, `rollback` |
| W3 | Medium | `vram_sampler` and `poller` keep the holder's lock descriptor: a driver killed by pid leaves the lock held by a `while true` loop; every later job exits 75 and its `restore_at_exit` gives up after 120 s | `lib.sh:598-600`; `decode.sh:12`; `vllm_reference.sh:98`; `verify_rows.sh:72-73`, `:126` | `kill -9` of a driver whose TERM was deferred by a long foreground client |
| W4 | Medium | `tools/ww up`, the manual restore every failure message names, starts production beside a running `white-whale-bench`: no lock, no check | `tools/ww:243-286` (`:270`); messages `lib.sh:466-467`, `:476`, `:590`; `turn_ttft.sh:274` | An operator or agent follows "restore it by hand: tools/ww up" while a held boot or an orphan runs |

### W1. `keep_previous` records a move that has not happened yet

- **Evidence (read):**
  - For a build, `keep_previous` runs before `docker build` (`build-image.sh:133`), and the build itself moves `latest`
    through `-t white-whale:latest` (`:130`, `:149`, `:174`). A build that fails after `:133` has moved `previous` and
    nothing else.
  - For `promote`, `keep_previous "$id"` (`:103`) is followed by `docker tag "$src" "$t"` (`:104`) with `$src` a name,
    resolved by docker after `previous` moved. The moving-tag refusal (`:96-98`) does not cover `white-whale:previous`.
  - The drift check (`:106`) compares `$src` with the moving tags, all resolved after the move: it passes in both cases.
- **Evidence (run, `probe_promote.py`):**
  - S1, `latest=B`, `previous=A`: `LATEST=1 promote white-whale:previous` prints `promoting white-whale:previous (id
    idA ...)`, then `+ docker tag white-whale:latest white-whale:previous`, `+ docker tag white-whale:previous
    white-whale:latest`. Replayed: `latest` still names B, `previous` names B; A keeps only its `white-whale:aaa` tag.
  - S2, the `cargo build` step fails after the tag line: `previous = latest = B`; `tools/ww rollback --dry-run` says
    `white-whale:previous names the same image as white-whale:latest ... ignored` and falls to the CHANGELOG guess.
- **Failing scenario:** an operator rolls back with `promote white-whale:previous` (the header offers `promote IMAGE`
  for any local image): the output reads like a roll, `tools/ww down && tools/ww up` restarts the same image, and the
  image that was `previous` is no longer reachable by that name. Or: a `LATEST=1` build fails (a compile error), and
  the next `tools/ww rollback` has lost its target to the CHANGELOG guess, which is one image too far back while the
  current image has no row ([pass 6, U4](code-review-ops-pass6-2026-12-13.md#u4-rollback-after-a-promote-skips-one-image)).
- **Bounded fix:** `promote` resolves `$src` to its id first and refuses `white-whale:previous` as a source (name the
  stable tag; `tools/ww rollback` is the rollback), or tags by id. Builds tag only `$tag`; after success,
  `keep_previous "$(docker image inspect -f '{{.Id}}' "$tag")"` and then the moving-tag retags, as `promote` does.
- **Test to add:** `tests/test_ww.py` `BuildImage`: `promote white-whale:previous` is refused before any tag line; a
  `LATEST=1` dry run prints the build before the `previous` tag line.

### W2. `white-whale:previous` follows `latest`, not production

- **Evidence (read):**
  - `keep_previous` reads `white-whale:latest` only (`build-image.sh:79`); a pin is a warning (`:110-114`), and the pin
    value is already in hand (`WW_TP2_IMAGE` from the env files, `:60-65`).
  - `rollback_target` reads `previous` before the pin file's history while production follows `latest`
    (`tools/ww:709-718`); the pass-7 fix removed the timestamp ordering against that history ("Removed" list of the
    pass-7 note).
- **Evidence (run, `probe_promote.py` S3):** `latest=B` (regressed), pin `white-whale:aaa` from an earlier `rollback`,
  `previous=A`. `LATEST=1 promote white-whale:ccc` warns about the pin and tags `previous=B`. `switch-image latest`
  removes the pin and appends `# ww: previous WW_TP2_IMAGE=white-whale:aaa` (newer than the tag move). `rollback
  --dry-run` prints `white-whale:bbb (from white-whale:previous ...)`: production ran A before C.
- **Failing scenario:** the sequence above, on a day with two regressions: the second `rollback` restarts the first
  regressed image. The pass-7 note documents the precedence ("the tag wins over an older unpin history line"); here
  the history line is the newer one.
- **Bounded fix:** `keep_previous` keeps the image production runs: the pin when one is set (resolved to an id, the
  tag `previous` then names the pinned image), else `latest`. One rule, "previous = what production ran before this
  move", and `rollback` is right in both states. Alternatively `switch-image latest` moves `previous` to the pin it
  drops.
- **Test to add:** `tests/test_ww.py`: the S3 sequence selects `white-whale:aaa`.

### W3. The sampler and poller helpers keep the lock

- **Evidence (read):**
  - The lock descriptor is not close-on-exec (`ww_env.sh:218`), by design for the drivers. `vram_sampler`
    (`lib.sh:598-600`) is a `while true` loop started with `&` after `server_up` took the lock (`decode.sh:12`,
    `vllm_reference.sh:98`); `poller` (`verify_rows.sh:72-73`) the same, started at `:126` under the session's lock.
  - They are killed by `HARNESS_BG_PIDS` or the drivers' own handlers on every trapped exit; a SIGKILL of the driver's
    pid runs no trap. Bash defers a TERM while a foreground child runs (`edit_scaling.py`, up to hours), so the
    operator's second signal is a SIGKILL.
  - The README's Helpers row states the rule ("a background helper of a lock holder keeps none of its descriptors");
    only `hang_watchdog.sh` follows it, and no test checks the others.
- **Evidence (run, `probe_sampler.py`):** driver `how=taken fd=10`, sampler started, `kill -9` of the driver: `flock -n`
  fails; `ww_gpu_lock_holders` names the sampler (`bash`) and its `sleep`; a new `ww_gpu_lock` exits 75 `held by pid N
  (bash), pid M (sleep) ...`.
- **Failing scenario:** `decode.sh` killed with `kill -9` after a TERM did nothing: production stays down (no trap), and
  every later driver, `tools/test_gpu.sh` and `restore_at_exit` (120 s) is refused with pids of `bash` and `sleep` to
  go by. Production comes back only by hand, which W4 makes a second hazard.
- **Bounded fix:** a `lib.sh` helper for background helpers, `bg CMD...` = `( ww_close_inherited_fds; exec "$@" ) &`
  (or `exec {WW_GPU_LOCK_FD}>&-` alone, keeping the helpers' own redirections), used by `decode.sh`,
  `vllm_reference.sh` and `verify_rows.sh`; a static test that every `& NAME=$!` in `benchmarks/harness/*.sh` goes
  through it or `hang_watchdog.sh`.
- **Test to add:** `tests/test_harness_restore.py` `GpuJobLock`: the probe's scenario frees the lock once the driver is
  gone; the static check above.

### W4. `tools/ww up` starts production beside a running harness engine

- **Evidence (read):**
  - `cmd_up` (`tools/ww:243-286`) checks the env files, the pin, the image and the pre-rename container, then runs
    `compose up` (`:270`). It takes no `WW_GPU_LOCK` and never asks `docker ps` about `white-whale-bench`.
  - The harness sends operators there: `lib.sh:466-467`, `:476`, `:590` ("restore it by hand: ... tools/ww up"),
    `turn_ttft.sh:274` ("a held boot is still running: production not restored"). Both engines bind port 8001 on the
    host network (`compose.yml`), and both allocate VRAM on the same cards while loading.
- **Evidence (run, `probe_ww_up.py`):** with a fake docker whose `ps` lists `white-whale-bench`, `tools/ww up` ran
  `compose ... up` and printed `serving ...`; no call mentioned the harness container.
- **Failing scenario:** a `turn_ttft.sh` step ends `production: DOWN` while its held boot serves (by design), or W3
  has blocked every automatic restore; the operator, or an agent reading the message, runs `tools/ww up`: the held
  measurement shares the cards with a booting production engine (a wrong result or an OOM), or `ww up` fails on the
  port and reports a broken production.
- **Bounded fix:** `cmd_up` refuses with exit 75 while a container named `white-whale-bench` runs (`docker ps -q -f
  name=^white-whale-bench$`), naming `docker compose -p white-whale-bench down` as the way to clear it, `--force`
  overriding; and takes `WW_GPU_LOCK` non-blocking when the file exists (the reentrant rule covers the harness's own
  restore). The messages then stay correct as written.
- **Test to add:** `tests/test_ww.py` `Up`: the probe's fake docker; `ww up` exits 75 and runs no `compose up`;
  `--force` runs it.

## 4. Not checked

- No GPU, Docker, build, `tools/test_all.sh` cargo step, `WrapperFreezeScope` (opt-in), or a real
  `clear_mode3_hang.sh` preflight (it needs docker).
- `ww_build.sh`'s test phase with a session's lock descriptor was read, not run (`:525`, `:555`, `:596`).
- The inode-only match of `_ww_lock_acquirer` (`ww_env.sh:169-171`) was reasoned from the live table, not staged: a
  colliding inode on another device cannot be created on purpose. Below Medium (a wrong pid in the refusal; a false
  admission only when that pid is also an ancestor).
- `python3 -m pytest`: not installed. The production checkout, the running session's files and lock were not opened.

## 6. Fixed (2026-12-14, branch `fix/ops-pass8`)

One rule per concern, in one place (W5, a CI flake in the same lock code, was added to this pass on 2026-12-14). The previous image stays one docker tag, now with one meaning ("what production
ran before this move of `latest`") and one ordered step that moves it; background loops start through one `lib.sh`
helper; `tools/ww up` takes the GPU job lock through the harness's own `ww_gpu_lock` instead of a second
implementation. No new env knob (`--force` is a flag of `ww up`).

| Finding | Change | File:line | Test |
|---|---|---|---|
| W1 | Every move of the moving tags is one step, `move_latest`: `keep_previous`, then the moving tags. A build tags `TAG` alone and moves the moving tags only after it succeeded, so a failed `LATEST=1` build moves no tag. `promote` resolves its source to an image id first, refuses `white-whale:previous` (and, as before, the moving tags) as the source, and tags by that id; `keep_previous` tags by id too. `TAG` may not be a moving tag or `white-whale:previous` | `deploy/build-image.sh:90`, `:107`, `:121`, `:127`, `:153`, `:206` | `test_ww.py` `PreviousTag` (stateful fake docker, the dry run's tag lines replayed): `test_promote_from_previous_or_latest_is_refused_before_any_tag` (S1: refused, no tag line, state unchanged; promoting `white-whale:aaa` swaps), `test_a_failed_latest_1_build_leaves_previous_intact` (S2: a missing recipe and a foreign shared target directory fail with no tag line; a good build prints the build, then `previous`, then the moving tags); `BuildImage` `test_a_latest_1_build_keeps_the_previous_image_after_the_build`, `test_promote_refusals` |
| W2 | `keep_previous` keeps the image production runs: the pin (`WW_TP2_IMAGE` from the shell or the env files, not a moving tag) when one is set, else `white-whale:latest`. `tools/ww rollback` keeps its order (pinned: the pin history; following `latest`: `white-whale:previous`); its docstrings, help and the source it prints now say "the image production ran before the last move of white-whale:latest" | `deploy/build-image.sh:81`, `:90`; `tools/ww:47`, `:713`, `:743` | `test_ww.py` `PreviousTag` `test_pinned_production_previous_is_the_pinned_image_and_rollback_selects_it` (S3: pin `aaa`, promote `ccc`, `switch-image latest`, `rollback --dry-run` selects `white-whale:aaa`; unpinned, the image `latest` named) |
| W3 | `lib.sh` `harness_bg CMD...` starts a background helper in a subshell that first runs `ww_close_inherited_fds`, and adds its pid to `HARNESS_BG_PIDS` (`HARNESS_BG_PID` for the caller). `decode.sh` and `vllm_reference.sh` (`vram_sampler`) and `verify_rows.sh` (`poller`) use it | `benchmarks/harness/lib.sh:606`; `decode.sh:12`; `vllm_reference.sh:98`; `verify_rows.sh:126` | `test_harness_restore.py` `GpuJobLock`: `test_a_killed_driver_leaves_no_background_helper_holding_the_lock` (driver takes the lock, starts the sampler, SIGKILL: the orphaned sampler runs, a fresh `ww_gpu_lock` takes the lock; the bare `&` of the probe still leaves it held by `bash`), `test_no_harness_script_backgrounds_a_loop_with_a_bare_ampersand` (static: no function with a loop and no `done` followed by a bare `&` outside `harness_bg`) |
| W4 | `tools/ww up` refuses with exit 75 while `white-whale-bench` runs (it names the container and `docker compose -p white-whale-bench down`), before anything changes. Its compose call runs under the GPU job lock: a `bash` that sources `tools/ww_env.sh`, takes `WW_GPU_LOCK` with `ww_gpu_lock` (non-blocking, reentrant: the restore's `tools/ww up` is a descendant of the holder) and execs compose; held by another job: exit 75 naming the holders. A missing lock file is not created (a root `ww up` would leave a root-owned file). `--force` skips both. `lib.sh` `production_env` keeps `WW_GPU_LOCK`, so the restore checks the run's own lock file; the lock names never reach compose. There is no `ww restart` subcommand; `down` is unchanged. The harness messages stay as written | `tools/ww:55-73`, `:285`, `:299`, `:789`; `benchmarks/harness/lib.sh:290` | `test_ww.py` `Up`: `test_up_refuses_beside_a_running_harness_engine_unless_forced` (exit 75, no compose call; `--force` runs compose), `test_up_holds_the_gpu_job_lock_while_compose_runs` (the fake docker finds the lock held during compose and no lock name in its environment; no file: none created), `test_up_refuses_while_another_gpu_job_holds_the_lock` (exit 75 naming the holder; a lock-holding parent's `ww up` proceeds) |
| W5 (added 2026-12-14, Medium, pre-existing on main: `test_harness_measuring.WrapperFreeze.test_gpu_suite_takes_the_gpu_job_lock` failed on CI for main 9301f283, e8d97935, 375ee4eb and passed for 76641323, 0bb4ff29) | Cause, reproduced deterministically: `ww_gpu_lock_holders` returned the pid `/proc/locks` records, which is only the process that took the lock. In the test, the test process took it, passed it to the wrapper (`WW_GPU_LOCK_FD`) and closed its own descriptor; the wrapper's orphaned watchdog kept the lock for a moment. The next session's `ww_gpu_lock` found the live test process (its ancestor) as "holder", returned `ancestor` without the lock, the watchdog exited, and the wrapper below then took the free lock itself (no "held by the caller" line). Fix: a holder is a live process with a descriptor on the file whose `/proc/<pid>/fdinfo` shows the `FLOCK`, i.e. it shares the open file description that holds the lock; one `find` over `/proc` as before, vanished processes skipped, `find` errors ignored without discarding its output. `_ww_lock_acquirer` and the `/proc/locks` read are removed. Waiters and plain opens are no longer listed as holders | `tools/ww_env.sh:140-146`, `:178-195` | `test_harness_restore.py` `GpuJobLock`: `test_a_lock_taker_that_closed_its_descriptor_is_no_holder` (fails on the old code: the child proceeded as `ancestor` beside the sibling that holds the lock; now exit 1 naming the sibling, then `taken` once it is gone), `test_an_exited_flock_child_leaves_the_ancestor_rule_deterministic` (`exec 9>>F; flock 9`: five children without the descriptor all get `ancestor`; the holder list is exactly the session, not its lock-less fd 8); the CI test passed 6 of 6 locally under `taskset -c 0` |

Tests adjusted: `test_ww.py` `WwTestCase` gives every `ww` run a private `WW_GPU_LOCK` and a `PATH` with the system
tools behind the fake docker and the deny stubs; `BuildImage` expects the tag lines after the build and by id;
`test_names.py` `ImageTags` reads the moving tags from the tag lines; `test_sandbox.py`
`test_production_env_keeps_the_sandbox_marker` expects `WW_GPU_LOCK` beside the sandbox names.

Docs: `docs/operate.md` (`ww up` row and its refusal list, rollback row, roll rows, "Upgrade and rollback"),
harness README ("GPU job lock": Helpers, new Manual restore row), `AGENTS.md` (image rules), `CONFIGURATION.md` via
`tools/configuration.toml` (`WW_GPU_LOCK`, `WW_RESTORE_CMD`), the headers of `build-image.sh`, `ww_env.sh`, `tools/ww`.

| Check | Result |
|---|---|
| `WW_TEST_SANDBOX=1 python3 -m unittest discover -s tests -p 'test_*.py'` | `Ran 541 tests in 163.368s`, `OK (skipped=21)`; `test sandbox: blocked-command log empty (9 expected calls)` (10 new tests: 8 for W1-W4, 2 for W5); the GitHub CI run on the final commit is green |
| `bash -n` on every changed shell file; `python3 -m py_compile` on `tools/ww` and the changed tests | Pass |
| `python3 tools/check_links.py`, `check_names.py`, `gen_configuration.py --check`, `gen_notes_index.py --check` | Pass |

- Not run: no GPU, Docker, build or `tools/test_all.sh` cargo step. `docker tag sha256:<id> NAME` (the by-id tags)
  was not run against a real daemon; the fakes accept it.
- Behaviour changes for operators:
  - `LATEST=1 deploy/build-image.sh promote white-whale:previous` is refused: roll back with `tools/ww rollback`, or
    promote the image's stable tag. `TAG` = a moving tag or `white-whale:previous` is refused for builds.
  - A `LATEST=1` build moves `latest` only after it succeeded; while production is pinned, `promote` and `LATEST=1`
    builds tag the pinned image `white-whale:previous`.
  - `tools/ww up` exits 75 while `white-whale-bench` runs or another job holds `/tmp/ds4-gpu-job.lock`
    (`WW_GPU_LOCK`); `--force` starts anyway.
- Behaviour changes for session scripts: start background loops with `harness_bg` (a bare `&` loop fails
  `test_harness_restore.py`); a session that holds the lock and runs `tools/ww up` itself proceeds (it is the
  holder's descendant), one that runs it while another job holds the lock gets exit 75.
