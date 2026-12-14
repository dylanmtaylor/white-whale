<!-- status: record
conclusion: Seventh read-only review of build, operations and harness tooling on main 71f9173a (CPU only, inside the test sandbox). The pass-6 fixes U1-U4 work as merged: every lib.sh driver takes the GPU lock, the reentrant rule holds for an inherited descriptor and a recorded ancestor, exit 75 names pid and command name only, restores wait for the lock, ww_measure.py passes the descriptor, a leaked WW_TEST_SANDBOX=1 is refused with exit 3 before any stop, promote records the replaced image and rollback prefers it. The suite runs 520 tests OK with an empty blocked-command log. Next tier, 5 Medium, no High: V1 the ancestor rule trusts a truncatable owner record (a stale record admits a boot beside a flock(1) holder; an `exec 9>` from any second script wipes it and refuses the session's own drivers), V2 the restore rule starts production beside an orphaned white-whale-bench, V3 the hang watchdog inherits the lock descriptor and holds it forever when orphaned (refusals then name no pid), V4 rollback loses its target after a LATEST=1 build or a promote from a worktree, V5 clear_mode3_hang.sh runs a session without the lock and restores around the rule. Low findings omitted on request.
link: code-review-ops-pass6-2026-12-13.md
-->
# Code review, seventh pass: build, operations and harness tooling (2026-12-13)

Seventh read-only review of the engine's build, operations and harness tooling, for whoever fixes the findings. It
checks the [pass-6](code-review-ops-pass6-2026-12-13.md) fixes (its section 6) as merged, claim by claim, then hunts
the next tier: lock-file races, descriptor leaks, exit paths that leave production down, and rollback precedence.
Nothing was changed outside this note and the notes index.

| Item | Value |
|---|---|
| Revision | `origin/main` `71f9173a` (merge of `fix/ops-pass6`) |
| Scope | `tools/ww_env.sh` `ww_gpu_lock`; `lib.sh` `gpu_lock_take`, `server_up`, `stop_production`, `restore_at_exit`, `harness_on_exit`; the eleven `lib.sh`-booting drivers, `warm_bracket.sh`, `turn_ttft.sh`, the session drivers, `clear_mode3_hang.sh`, `hang/hang_watchdog.sh`; `tools/ww_build.sh` `test_lock`, `tools/test_gpu.sh`, `tools/ww_measure.py run`; `deploy/build-image.sh promote` and `deploy/.previous-latest`; `tools/ww rollback`; the `WW_TEST_SANDBOX=1` refusals |
| Method | CPU only, every run inside the sandbox (`python3 -m unittest`, or a probe that imports `tests/_sandbox.py` first). Probes used the pass-6 fixture's fake `docker`, a stub restore command, a scratch `WW_PROD_REPO`, private lock and marker files, scratch git repositories for `build-image.sh` and `tools/ww`. No docker, `nvidia-smi`, systemd, port 8001, GPU, production checkout, real `/tmp/ww-*` path or `models/.env` was touched |
| Probe scripts | Outside the repo (`/tmp/rv7/`), not committed: `common.py` (fixture), `probe_ancestor.py` (V1), `probe_orphan.py` + `probe_orphan2.py` (V2), `probe_watchdog.sh` (V3), `probe_latest_build.py` + `probe_wt_promote.py` (V4), `run_tests.sh` (the suite) |
| Severity | High: production or data at risk without an operator mistake. Medium: a realistic path to a wrong result, a stuck session or production down. Only High and Medium are reported (the brief); Low findings are left out |

## 1. Checks run

| Command | Result |
|---|---|
| `WW_TEST_SANDBOX=1 python3 -m unittest discover -s tests -p 'test_*.py'` | `Ran 520 tests in 153.974s`, `OK (skipped=21)`; `test sandbox: blocked-command log empty (8 expected calls)` |
| `python3 -m unittest -v test_harness_restore.GpuJobLock test_harness_restore.LeakedSandboxFlag test_warm_bracket.RealPathSafetyTests test_harness_measuring.WrapperFreeze.test_gpu_suite_takes_the_gpu_job_lock test_ww.Images test_ww.BuildImage` | `Ran 43 tests`, `OK`; blocked-command log empty |
| `probe_ancestor.py` A: a session's record stays while a `flock FILE sleep` holds the lock; the session runs `decode.sh` | `decode.sh` booted: `tools/ww down` ran, `compose up` was called, restore ran (V1) |
| `probe_ancestor.py` B: a second script runs `exec 9>"$WW_GPU_LOCK"; flock -n 9 \|\| exit 2` while a session holds the lock; the session runs `mixed.sh` through Python | The owner line is empty afterwards; `mixed.sh` exits 75 "held by another process" (V1) |
| `probe_orphan.py` / `probe_orphan2.py`: `turn_ttft.sh STEP=release` and `STEP=end` with `white-whale-bench` running and no `HELD` (a hold killed while booting) | Both restore production; the stub restore saw `bench_running=yes`; no `compose -p white-whale-bench … down` in the step (V2). Control: `decode.sh` with the same stale container takes it down first (`harness_on_exit` `server_down`) |
| `probe_watchdog.sh`: a driver takes the lock, starts `hang/hang_watchdog.sh &` against a closed port, exits without killing it | The watchdog lives on with one descriptor on the lock; `flock -n` fails; `ww_gpu_lock` is refused with "held by another process" (no pid); the lock frees only when the watchdog is killed (V3) |
| `probe_latest_build.py` A: `DRY_RUN=1 LATEST=1 build-image.sh host` / `source`, then `tools/ww rollback --dry-run` with a record from an earlier promote | Neither build mentions a record; rollback prints `white-whale:bbb (from CHANGELOG.md)` and `white-whale:latest moved since … ignored` while production ran `aaa` (V4) |
| `probe_wt_promote.py`: `promote` from a scratch checkout without `deploy/.env` | `+ record deploy/.previous-latest: previous=white-whale:aaa …`, relative to the invoking checkout; no checkout warning (V4) |
| Grep: `exec 9>` (truncating) on the GPU lock | 8 committed session scripts under `benchmarks/results/agents/` (`session-f`, `session-m`, `session-o`, `session-q`, `head-parallel-mixed`, `identity-concurrency` ×2); none in `tools/` or `benchmarks/harness/` (V1) |
| Grep: `& NAME=$!` helpers and `HARNESS_BG_PIDS` in `benchmarks/harness/*.sh` | `decode.sh` registers its sampler; `warm_bracket.sh`, `prefix_share.sh`, `vllm_reference.sh`, `verify_rows.sh` kill theirs in their own handler; `confidence_trace_boot.sh:102` kills its watchdog only on the success path (V3) |
| Read: `ww_build.sh:525` `exec 9>>"$LEGACY_LOCK"` | A session's `WW_GPU_LOCK_FD=9` is replaced in the wrapper; `test_lock` then depends on the ancestor rule (step 1 skips fd 9: it names the legacy lock). Correct today, fragile under V1 |

## 2. Pass-6 fixes

| Fix | Claim | Verified | Evidence |
|---|---|---|---|
| U1 | `server_up` and `stop_production` take `WW_GPU_LOCK` first, before the trap and before production is stopped | Yes | `lib.sh:342`, `:369`; `gpu_lock_take` `:318-325`; `test_each_lib_driver_refuses_while_another_process_holds_the_lock` (eleven drivers, exit 75, no stop, no compose, no restore) |
| U1 | Refusal names the holder's pid and command name, never its arguments | Yes | `ww_env.sh:165`, `:193-203` (`/proc/<pid>/comm`, `/proc/locks`); the test asserts `held by pid N (sleep)` and no `sleep 120` |
| U1 | A refused run stops nothing, takes no engine down, restores nothing | Yes | `lib.sh:438-440` (`HARNESS_REFUSED`), `:556-562`; `test_two_unrelated_drivers_cannot_both_boot` (the other job's engine stays up) |
| U1 | `restore_at_exit` restores only while the run can hold the lock (`WW_GPU_LOCK_RESTORE_WAIT_S`, 120 s) | Yes | `lib.sh:441-445`; `CONFIGURATION.md:767` |
| U2 | Reentrant: an inherited descriptor (`WW_GPU_LOCK_FD` first, then any; `flock FILE cmd`) or a recorded ancestor owner | Yes, with the V1 caveat | `ww_env.sh:171-185`; `test_a_child_driver_with_the_inherited_descriptor_proceeds`, `test_a_session_that_holds_the_lock_runs_its_drivers_and_the_python_wrapped_ones`, `test_an_inherited_gpu_lock_counts_as_held` |
| U2 | The six session-level drivers take it at their start; `turn_ttft.sh` before each step that stops production | Yes | `warm_bracket.sh:178`, `vllm_reference.sh:78`, `prefix_grid.sh:128`, `verify_rows.sh:42`, `prefix_share.sh:51`, `gate.sh:8`; `turn_ttft.sh:345-348` (`take_gpu`, wait 120 s) at `:434`, `:470`, `:480` |
| U2 | The T3 gate uses the same call; `ww_measure.py run` passes the descriptor | Yes | `ww_build.sh:147-157`, `:162`, `:596`; `ww_measure.py:146-154`, `:170`; `test_gpu_suite_takes_the_gpu_job_lock` |
| U2 | Per-driver `exec 9>…; flock -n 9`, `wait_gpu_lock`, the guards' `guard.lock` removed | Yes | `test_the_lock_is_taken_in_lib_sh_not_per_driver` (grep of every harness script) |
| U1 docs | The "every harness boot holds it" claims name the reentrant rule | Yes | `docs/testing.md:140`, `ww_build.sh:81-88`, `test_gpu.sh:195-201`, harness README "GPU job lock" (`:177-201`), AGENTS.md rule, `CONFIGURATION.md:765-767`, `:789` |
| U3 | `lib.sh` refuses a leaked `WW_TEST_SANDBOX=1` first, exit 3, before anything is stopped or written | Yes | `lib.sh:38-43` (before `source ww_env.sh`, before `mkdir`); every driver sources `lib.sh` before its first `compose`/`stop` call (`turn_ttft.sh:258`, `warm_bracket.sh:177`, `vllm_reference.sh:28`, …); `test_the_reviewers_probe_refuses_before_any_stop` |
| U3 | A refused `tools/ww down` (exit 3) is fatal: no docker fallback, no restore | Yes | `lib.sh:375-382` (the `\|\| true` is gone); `test_a_refused_ww_down_never_falls_back_to_docker` |
| U3 | The refusals say "unset WW_TEST_SANDBOX to run for real" | Yes | `tools/ww:801-806`, `build-image.sh:50-54`, `lib.sh:40-41`, `:379-380` |
| U4 | `promote` records the replaced image (tag, id, promoted image and id, UTC time) in `deploy/.previous-latest`, gitignored, atomically; `DRY_RUN=1` prints it | Yes | `build-image.sh:84-114` (`.tmp` + `mv -f`); `.gitignore:10-11`; `test_promote_records_the_image_it_replaces` |
| U4 | `rollback` (no pin) prefers the record while `white-whale:latest` still names the promoted image, takes newer pin-file history instead, names its source, ignores a stale record with a note | Yes | `tools/ww:683-698`, `:701-729`; the reviewer's `aaa`/`ccc`/`bbb` case and the three pass-6 tests; `docs/operate.md:20`, `:41` |

## 3. New findings (next tier)

Nothing at High. Five Medium:

| Id | Severity | Finding | File:line | Trigger |
|---|---|---|---|---|
| V1 | Medium | The ancestor rule trusts the owner record: a stale record admits a boot beside a `flock(1)` holder; any `exec 9>FILE` wipes it and the session's Python-launched drivers and GPU tests are refused | `ww_env.sh:181-185`, `:187-190`; `ww_build.sh:525` | A session that released and re-takes the lock; a second script with the committed `exec 9>` pattern |
| V2 | Medium | The restore rule starts production beside an orphaned `white-whale-bench`; `turn_ttft.sh` never takes a dead hold's engine down | `lib.sh:432-464`; `turn_ttft.sh:268-295`, `:318-334`, `:355-358` | A hold killed without its trap (oomd, SIGKILL), then `STEP=release`, `STEP=end` or any failing step |
| V3 | Medium | `hang_watchdog.sh` inherits the lock descriptor, never ends on its own, and is not killed on every exit path: an orphan holds the lock forever and refusals name no pid | `hang_watchdog.sh:112-121`; `confidence_trace_boot.sh:102`, `:131`; `warm_bracket.sh:281`; `ww_env.sh:193-203` | `confidence_trace_boot.sh` interrupted; a hold's `warm_bracket.sh` killed alone |
| V4 | Medium | Rollback loses its target when `white-whale:latest` moves by `LATEST=1 build-image.sh host\|source` (no record) or when `promote` runs from a worktree (record in the wrong checkout) | `build-image.sh:95`, `:109-111`, `:124-126`; `tools/ww:48`, `:695-697`, `:723-729` | A `LATEST=1` build, or a promote from the worktree the session built in, then `tools/ww rollback` |
| V5 | Medium | `clear_mode3_hang.sh` runs a copied `session.sh` that holds no session lock and calls `restore_production` directly | `clear_mode3_hang.sh:66`, `:102`, `:106`; the copy's `restore_production` (r3-kernels `session.sh:22`) | Another GPU job starts between two arms of the clearance plan |

### V1. The ancestor rule trusts a truncatable owner record

- **Evidence (read):**
  - Step 2 of `ww_gpu_lock` (`ww_env.sh:181-185`) accepts the lock when the pid in the file's first line is an
    ancestor, has the file open, and *someone* holds the lock (`! flock -n "$f" true`). It never checks that the
    ancestor's own descriptor holds it.
  - Step 3 writes the record with `>` (`:189`) only when it takes the lock; step 1 ("inherited") and `flock FILE cmd`
    holders write nothing, so the record names the last library taker, alive or not.
  - The record is a plain file: `exec 9>FILE` from any process truncates it. All 8 committed session scripts open the
    lock that way (section 1); only the README since pass 6 says `>>`.
  - `ww_build.sh:525` re-opens fd 9 for the legacy lock, so a session's `WW_GPU_LOCK_FD=9` reaches `test_lock`
    through the record alone.
- **Evidence (run, `probe_ancestor.py`):**
  - A: the session takes the lock (record `pid=<session>`), releases it with `flock -u`, an unrelated
    `flock FILE sleep` takes it, the session runs `decode.sh`: production stopped, `compose up` called, two GPU jobs.
  - B: the session holds the lock; a second script runs `exec 9>"$WW_GPU_LOCK"; flock -n 9 || exit 2` (refused, as
    intended) and leaves the record empty; the session's Python-launched `mixed.sh` exits 75 "held by another
    process": the session is refused its own boot.
- **Failing scenario:** a running session (AD-style, holding the lock across boots) and a second agent that starts a
  session script copied from `benchmarks/results/agents/…`. The second script exits 2 as designed, but the first
  session's next Python-launched driver, or its `tools/test_gpu.sh`, is refused; its `STEP=end` or `restore_at_exit`
  still works (own descriptor), so production comes back, but the session is broken mid-run with a misleading message.
  Variant A needs a session that releases the lock between steps (`flock -u`), against the README's advice.
- **Bounded fix:** decide the ancestor rule from the kernel, not the file: read the pid that holds the `FLOCK` on the
  file's inode from `/proc/locks` (the code already does this for the refusal message, `:197-200`) and accept only when
  that pid is an ancestor. Keep the record for people. The refusal message then also survives a wiped record.
- **Test to add:** `tests/test_harness_restore.py` `GpuJobLock`: probe A refuses (exit 75); probe B proceeds (the
  session's driver boots after a second script's `exec 9>`).

### V2. The restore rule starts production beside an orphaned harness engine

- **Evidence (read):**
  - `_restore_at_exit` (`lib.sh:432-464`) checks production, the refusal flag, the lock and the host rule, then runs
    `restore_production`. It never checks `docker ps -q -f name=^white-whale-bench$`.
  - `harness_on_exit` (`:563-567`) runs `server_down` before the restore, so `lib.sh` drivers are covered.
  - `turn_ttft.sh`'s `on_exit` (`:268-295`) has no `server_down`: the hold owns the engine. `release()` (`:318-334`)
    waits 10 min for `DONE`, then continues without taking the engine down; `boot()` (`:358`) dies with exit 2 when the
    engine runs, with `STOPPED=1` already set (`:434`, `:470`), so `on_exit` restores.
  - `tools/ww up` takes no lock and does not look at the harness project either.
- **Evidence (run, `probe_orphan.py`, `probe_orphan2.py`):** production down, `production-stopped` marker present,
  `white-whale-bench` running, no `HELD` (a hold killed while booting). `STEP=release` and `STEP=end` both restore;
  the stub restore saw `bench_running=yes`; no bench `compose … down` in the step. Control: `decode.sh` with the same
  stale container takes it down first.
- **Failing scenario:** a `turn_ttft.sh` hold dies without its trap (the 2026-12-09 oomd kill left exactly such a
  `white-whale-bench`). The next step, or `STEP=end`, starts production on the cards the orphan holds: both bind
  port 8001 on the host network (`compose.yml:13`), so `ww up --wait` fails (`RESTORE-FAILED`, production DOWN) or, if
  the orphan is wedged, both engines allocate VRAM on the same cards.
- **Bounded fix:** `_restore_at_exit` refuses to start production while a `$SERVICE` container runs (the run holds the
  lock by then, so it may `server_down` it first and log that it did); `turn_ttft.sh` `release()` takes the engine down
  when `DONE` does not appear, and `boot()` when it finds the engine running with a `HELD` of this session.
- **Test to add:** `tests/test_harness_restore.py` `TurnTtftEndOfStep`: the probe's scenario; the restore sees no
  `run.white-whale-bench`, or the step ends `production: DOWN` with the reason.

### V3. The hang watchdog inherits the lock and can hold it forever

- **Evidence (read):**
  - The taker's descriptor is not close-on-exec (`exec {fd}>>`, `ww_env.sh:187`): every child inherits it, on purpose
    for the hold (`turn_ttft.sh:368`).
  - `hang/hang_watchdog.sh` is started with a plain `&` by `warm_bracket.sh:281`, `confidence_trace_boot.sh:102` and
    the r3-kernels `arm.sh:92` that `clear_mode3_hang.sh` copies. Its loop (`:112-121`) `continue`s on every curl
    failure and never checks whether `$SVC` still exists: once the engine is gone it polls forever.
  - `confidence_trace_boot.sh` kills it only on its success path (`:131`); it is not in `HARNESS_BG_PIDS`, so an
    interrupt (`exit 130` to `harness_on_exit`) leaves it running. `warm_bracket.sh` kills its `WD` in `on_exit`, but a
    hold killed alone (SIGKILL of the one pid) leaves it too.
  - When the acquirer is dead, the refusal has no pid: the record names the dead taker (`_ww_has_open` fails) and
    `/proc/locks` names the dead acquirer (`:198-200`), so the message is "held by another process".
- **Evidence (run, `probe_watchdog.sh`):** the driver exits with the watchdog left running; the watchdog holds one
  descriptor on the lock; `flock -n` fails; `ww_gpu_lock` is refused without a pid; the lock frees only when the
  watchdog is killed. A `kill` on the normal path is deferred by bash until the current `sleep $POLL` ends (≤ 30 s),
  within the 120 s restore wait: that path is fine.
- **Failing scenario:** Ctrl-C on `confidence_trace_boot.sh`, or a hold's `warm_bracket.sh` killed by pid. Every later
  job exits 75 "held by another process"; `take_gpu` and `restore_at_exit` give up after 120 s; production stays
  DOWN until someone finds the watchdog without a pid to go by.
- **Bounded fix:** `hang_watchdog.sh` drops the lock at start (close every descriptor of this process that names
  `WW_GPU_LOCK`; a `ww_gpu_lock_drop` helper in `ww_env.sh`) and ends its loop when `docker ps -q -f name=^$SVC$` is
  empty; `confidence_trace_boot.sh` adds its watchdog to `HARNESS_BG_PIDS`; the refusal, when the acquirer is dead,
  scans `/proc/[0-9]*/fd` for the lock's inode and names the live holders.
- **Test to add:** `tests/test_harness_hang.py`: the watchdog started with an inherited held descriptor does not hold
  the lock and exits once the fake `docker ps` shows no engine; `test_harness_restore.py`: the interrupted driver's
  trap kills it.

### V4. Rollback loses its target after a LATEST=1 build or a worktree promote

- **Evidence (read):**
  - `LATEST=1 deploy/build-image.sh host|source` moves the moving tags (`build-image.sh:124-126`) and records nothing;
    `docs/operate.md:42` still offers it ("production follows a new build").
  - `promote` writes `deploy/.previous-latest` relative to its own checkout (`:95`, `:109-111`) and checks nothing
    about that checkout; `tools/ww` reads only its own (`tools/ww:48`). Sessions build and test from worktrees.
  - `rollback` ignores a record once `white-whale:latest` moved (`:695-697`, a note) and falls to the CHANGELOG guess
    (`:723-729`): the row after the `(= latest)` row, one image too far back while the new image has no row (pass 6,
    U4).
- **Evidence (run, `probe_latest_build.py`, `probe_wt_promote.py`):** after the `LATEST=1` build, `rollback --dry-run`
  prints `white-whale:bbb (from CHANGELOG.md)` plus the "moved since … ignored" note while production ran `aaa`.
  From a checkout without `deploy/.env`, `promote` prints `+ record deploy/.previous-latest: previous=white-whale:aaa …`
  and no warning; the production checkout's `rollback --dry-run` then prints `white-whale:bbb (from CHANGELOG.md)`.
- **Failing scenario:** the operator rolls with `LATEST=1 deploy/build-image.sh host` (or promotes from the session's
  worktree, where the image was built), sees a regression, runs `tools/ww rollback`: production goes to an image older
  than the one it ran, and one older than the prompt-path epoch also needs the tier wipe.
- **Bounded fix:** make the record host-global and write it on every move of `white-whale:latest`: `promote` and the
  `LATEST=1` build tag the replaced image `white-whale:previous` (a docker tag, independent of checkouts), and
  `rollback` resolves it (preferring a `white-whale:<sha>` tag of that id, and checking the tag still names the id).
  Until then: `promote` warns when the checkout has no `deploy/.env` or is a linked worktree.
- **Test to add:** `tests/test_ww.py` `BuildImage`: `DRY_RUN=1 LATEST=1 … host` prints the record (or the tag move);
  `Images`: rollback after the build selects the image that ran.

### V5. clear_mode3_hang.sh runs a session without the lock and restores around the rule

- **Evidence (read):**
  - `clear_mode3_hang.sh` rewrites the r3-kernels `session.sh` / `arm.sh` at run time (`:66`) and runs the copy
    (`:106`). The copied `session.sh` takes no lock; each `arm.sh` takes and releases it inside `server_up`, so the
    cards are free between arms. At its end it calls `restore_production` directly (r3-kernels `session.sh:22`), outside
    `restore_at_exit`'s lock wait; `test_no_driver_restores_around_the_rule` only sees `benchmarks/harness/*.sh`.
  - The outer trap (`:102`) sources `lib.sh` in a subshell and runs `restore_at_exit`, which is correct but comes after
    the copy's direct restore.
- **Failing scenario:** another GPU job (`tools/test_gpu.sh`) starts between two arms of the 1.5 h plan. The next
  `arm.sh` is refused (exit 75) before writing `DONE-<label>`; `session.sh` reads an empty rc, stops, and runs
  `restore_production`: production boots on the cards the GPU tests use.
- **Bounded fix:** `clear_mode3_hang.sh` takes the lock for the whole run (`gpu_lock_take` after sourcing `lib.sh`;
  the copies inherit it) and its rewrite replaces the copy's `restore_production` line with nothing (the outer trap
  restores). Or retire the script into the dated record it copies from.
- **Test to add:** `tests/test_harness_restore.py` `StaticTrapTests`: the dry-run output of `clear_mode3_hang.sh`
  contains no `restore_production` outside `lib.sh`.

## 4. Not checked

- No GPU, Docker, build, `tools/test_all.sh` cargo step, `WrapperFreezeScope` (opt-in) or `clear_mode3_hang.sh`
  (its preflight needs docker).
- `turn_ttft.sh release()` with a `HELD` and no `DONE` (the 10 min wait) was read, not run; the probes used the
  no-`HELD` variant of the same path.
- `python3 -m pytest`: not installed. The production checkout and session AD's files were not opened.
