<!-- status: record
conclusion: Fourth read-only review of build, operations and harness tooling on main d2d93c68 (CPU only; Python suite 484 OK, 5 skipped; CI green). The pass-3 fixes R1-R5 and the API pass-4 P1 fix do what their fixed sections claim for the cases they name. 4 new Medium findings, no High: (S1) the production checkout still counts as dirty during every session, because session results are written untracked into benchmarks/results/agents/, so white-whale:latest still never moves from a tag-less build when rolls happen; (S2) the documented way back to following latest (remove the bridged file's WW_TP2_IMAGE line) leaves the deploy/.env pin, so tools/ww and the harness restore run the pinned image while model-cli runs latest; (S3) after a CHAIN=1 step, a turn_ttft.sh step refused by its early checks, STEP=end included, restores nothing and prints no production line; (S4) test_gpu.sh checks the GPUs before the wrapper's wait for the end of a session, and a session's end clears its protocol line before it restores production, so the GPU tests start on cards production is booting on. The lib.sh trap function behaves as documented for every trap call in the repo; its edge cases (lowercase exit, posix mode, re-sourcing, a chained body naming harness_on_exit) are Lows.
link: code-review-ops-pass3-2026-12-13.md
-->
# Code review, fourth pass: build, operations and harness tooling (2026-12-13)

Fourth read-only review of the engine's build, operations and harness tooling, for whoever fixes the findings. It
checks the [pass-3](code-review-ops-pass3-2026-12-13.md) fixes (its section 7) and the
[API pass-4](code-review-api-pass4-2026-12-13.md) P1 fix (its section 5) as merged, then the next tier. Nothing was
changed outside this note.

| Item | Value |
|---|---|
| Revision | `origin/main` `d2d93c68` (merge of `fix/api-pass4`) |
| Scope | `.claude/` ignore and the `latest` rule, `ww switch-image` / `rollback` bridged write, `harness_on_exit`, the `trap` function, `harness_at_exit`, `CHAIN=1`, `boot_check`, the test phase and `test_gpu.sh`, `HANG_CAPTURE_ENV`, `hang_watchdog.sh` on `/health` 503, `FATAL_RE` / `FATAL` |
| Method | CPU only: Python suite, `bash -n`, probes built on the stub fixtures of `tests/test_harness_restore.py`, `tests/test_ww.py` and `tests/test_harness_measuring.py` (scripts in `/tmp`, outside the repo), `DRY_RUN=1` builds in a temporary clone. No GPU, no harness driver against Docker, no real build touched |
| Host | Session AD runs from the production checkout (`/home/theo/llm/white-whale`, branch `session/ad-20261213` at `d2d93c68`); only files were read there |
| Severity | High: production or data at risk without an operator mistake. Medium: a realistic path to a wrong result, a stuck session or production down |

## 1. Checks run

| Command | Result |
|---|---|
| `python3 -m unittest discover -s tests -p "test_*.py"` | `Ran 484 tests in 176.723s`, `OK (skipped=5)` |
| `gh run list -L 3 --branch main` | `d2d93c68` merge and the two before it: `completed success` |
| `bash -n` on `lib.sh`, `turn_ttft.sh`, `warm_bracket.sh`, `confidence_trace_boot.sh`, `clear_mode3_hang.sh`, `hang_watchdog.sh`, `test_gpu.sh`, `ww_build.sh`, `build-image.sh`; `py_compile tools/ww` | clean |
| Probes T1–T6: stub drivers that source `lib.sh`, arm, then call `trap` | Section 3 |
| Probe T7: `turn_ttft.sh STEP=release CHAIN=1`, then `STEP=release` and `STEP=end` with `WW_IMAGE=` | both rc 2, `turn_ttft: set WW_IMAGE …`, 0 restores, no stdout line (S3) |
| Probe: `DRY_RUN=1 build-image.sh source` in a clone with the real `.gitignore`, `deploy/.env`, a worktree in `.claude/worktrees/` and an untracked `benchmarks/results/agents/session-zz-20261213/run.log` | porcelain `?? benchmarks/`; tags `white-whale:0399441` only; "the checkout has uncommitted changes or untracked files" (S1) |
| Production checkout, files only | `.gitignore:36` `/.claude/` present. `benchmarks/results/agents/session-ad-20261213/` exists; `git ls-tree d2d93c68` lists nothing under it and `git check-ignore` exits 1 (S1). The worktree guard refuses `git` in the shared checkout, so its own dry run was not run |
| Probe: `ww switch-image`, then the bridged line removed as `docs/workstation.md:47` says, then `ww env --json` | `WW_TP2_IMAGE` `white-whale:abc1234` from `deploy/.env` (S2) |
| Probe: `test_gpu.sh` with stub `cargo` / `nvidia-smi`, a live protocol line, free cards; after 4 s the line goes and the cards turn busy | `cargo test --release --locked --lib flt … busy=[4242, white-whale (production)]`, rc 0 (S4) |
| Probe: read-only bridged file, `ww switch-image` | rc 1, `PermissionError` traceback; `deploy/.env` already pinned; key not printed (Low) |
| Probe: `bash --posix -c 'source lib.sh'` at `d2d93c68` and at `e3c41b38~1` | exit 2 ``lib.sh: line 458: `trap': is a special builtin``; before the fix: sources, rc 0 (Low) |

## 2. Pass-3 and P1 fixes

| Fix | Claim | Verified | Remaining gap |
|---|---|---|---|
| R1 ignore | `/.claude/` ignored, agent worktrees never count | Yes: `.gitignore:36`; `test_an_agent_worktree_in_the_production_checkout_does_not_hold_latest` passes | S1: session results still dirty the checkout |
| R1 bridge | `switch-image` / `rollback` also write `WW_TP2_IMAGE` into the bridged file, key line kept, never printed | Yes: `tools/ww:535-546`; probe keeps other lines and mode 0600 (in-place write) | S2 (way back); Lows: not atomic, half-applied on a read-only file |
| R2 handler | `set +eEu`, `trap - ERR`, `kill … \|\| true` | Yes: `lib.sh:483`, `:487`; the three R2 suite cases pass | — |
| R2 `trap` function | A `trap BODY EXIT` in the arming shell replaces the chained body; subshells and other signals reach the builtin | Yes for every form used in the repo (section 3) | Lows in section 3 |
| R2 `harness_at_exit` | Adds cleanup run before the restore | Yes: `lib.sh:441`; suite case | — |
| R3/R4 restorer | Idle restorer, `last-step`, `WW_TURN_IDLE_RESTORE_S` removed; `CHAIN=1` an explicit opt-out | Yes: no reference outside notes and results; the env-registry entry is gone (CI run 49201076389) | S3: a refused step after `CHAIN=1` |
| R3 `boot_check` | Every refusal before `stop_production` | Yes: `turn_ttft.sh` `boot` and `cold` / `seed` call `boot_check` first; `test_a_refused_step_stops_nothing` passes | — |
| R5 test phase | Starts only when no session is in progress | Yes: `ww_build.sh:551` `wait_until_clear tests`; suite case | S4 |
| R5 `test_gpu.sh` | GPU check after the compile, per target | Yes: `test_gpu.sh:206` before each target | S4: the wrapper's wait follows the check |
| P1 env | `HANG_CAPTURE_ENV` (`WW_FAULT_EXIT_SECONDS=0`) on hang and core boots | Yes: `lib.sh:248`; `warm_bracket.sh:104`; `confidence_trace_boot.sh:94`; `clear_mode3_hang.sh` `CB=` | Low: `CORES=1 WATCHDOG=0` |
| P1 watchdog | `/health` 503 `down` fires one capture; `starting` never | Yes: `hang_watchdog.sh` `engine_down` / `capture`; five stub cases in `tests/test_harness_hang.py` pass | — |
| P1 greps | `FATAL_RE` = `FATAL`, both with `engine down:` and `step hang:` | Yes: `lib.sh:251`, `warm_bracket.py:82`, `prefix_grid.py scan` | Session hold scripts: see below |

**Per-boot `fatal-grep` of session scripts.** The hold scripts (`hold_*.sh` of sessions AA–AD) grep the engine log
with their own hand-written pattern; none sources `FATAL_RE`. The engine's line
`engine down: step hang: no inference step completed for … s …` matches none of the AA–AC patterns
(`panic|fatal|illegal|CUDA error|terminating worker|Warp MMU|timeout`, case-insensitive). Session AD's scripts in the
production checkout already add `engine down` by hand. Future sessions do not pick the pattern up through `lib.sh`:
they must be told, or copy AD's scripts.

## 3. The `trap` function

`lib.sh:444-458` defines a shell function `trap`. It routes only when `HARNESS_RESTORE_PID` equals `$BASHPID`, that
is in the shell that ran `install_restore_trap` (directly or through `server_up`).

| Call site | Shell | Behaviour |
|---|---|---|
| `decode`, `mixed`, `long_ctx`, `perf_capture`, `gate`, `quality`, `profile`, `agent_tail`, `prompts`, `repro196`, `confidence_trace_boot` | Armed | No `trap` call after arming (the matches are comments) |
| `warm_bracket.sh`, `turn_ttft.sh`, `prefix_grid.sh`, `prefix_share.sh`, `verify_rows.sh`, `vllm_reference.sh` (`trap on_exit EXIT; HARNESS_RESTORE_ARMED=1`, `trap - EXIT; trap '' INT TERM HUP`, the mock `trap 'kill $MP…' EXIT`) | Own handler: `HARNESS_RESTORE_PID` empty | Builtin, unchanged |
| `lib.sh:167` `trap measure_clear EXIT` at source; `_exit_trap_body` `$(trap -p EXIT)` | Unarmed; command substitution | Builtin; the parent's trap string stays visible in `$(…)` (T5) |
| `hang_watchdog.sh:32`, `ww_build.sh:461-476`, `clear_mode3_hang.sh:102-103` | Do not source `lib.sh` (the `clear_mode3_hang.sh` `EXIT` body sources it in a subshell, unarmed) | Builtin |
| Historical session scripts (`trap on_exit EXIT` before `server_up`; r74 `job3.sh` `trap - EXIT` after it) | Armed by `server_up` | `on_exit` chained; `trap - EXIT` drops only the chained body, the restore still runs once (production already up: no second restore) |
| `bash -c` children that source `lib.sh` | New process: `lib.sh:96` resets the state | Builtin until they arm (T6) |

Probe results in an armed shell (T5, `set -u`, a function with `local trap=x`): `trap -- BODY EXIT`, `trap '' EXIT`,
`trap - EXIT`, a `trap` inside a function, `trap` with no arguments and `trap -p EXIT` all behave as documented; one
restore, `production: up` last. A `local trap` variable does not touch the function (separate namespaces).

## 4. New findings

| Id | Severity | Finding | File:line | Trigger |
|---|---|---|---|---|
| S1 | Medium | The production checkout still counts as dirty during every session: session results are untracked files in it, so a tag-less build never moves `white-whale:latest` when a roll happens | `deploy/build-image.sh:67`, `:80`; sessions write `benchmarks/results/agents/<session>/` in the production checkout | Any build from `/home/theo/llm/white-whale` before the session's results are committed (now: `session-ad-20261213/`) |
| S2 | Medium | The documented way back to `latest` (remove the bridged line) leaves the `deploy/.env` pin: `tools/ww` and the harness restore keep the pinned image, `model-cli` runs `latest` | `docs/workstation.md:47`; `tools/ww:516-532` | The first `switch-image` from the R1 fallback, then the documented undo |
| S3 | Medium | After a `CHAIN=1` step, a step refused by the checks before its `EXIT` trap, `STEP=end` included, restores nothing and prints no `production:` line | `benchmarks/harness/turn_ttft.sh:229-237`; trap installed later (`trap on_exit EXIT`) | The next step from a new shell without `WW_IMAGE`, or after the image was pruned |
| S4 | Medium | `test_gpu.sh` checks the GPUs before the wrapper's wait for the end of a session; that end clears the protocol line before production boots, so the GPU tests start on cards production is booting on | `tools/test_gpu.sh:206-207`; `tools/ww_build.sh:551`; `benchmarks/harness/lib.sh:373` | `test_gpu.sh` while a session's driver runs with the cards momentarily free |

### S1. The latest rule still does not fire when a roll happens

- **Evidence (verified):**
  - `build-image.sh:67` counts any `git status --porcelain` line, ignored paths excepted.
  - Sessions run from the production checkout and write their results there (session AC `session.sh`:
    `cd /home/theo/llm/white-whale`, `S=$PWD/benchmarks/results/agents/session-ac-20261213`). Those files stay
    untracked until the session's commit; `session-ad-20261213/` is untracked and not ignored now (section 1).
  - Temporary clone with the real `.gitignore`, a worktree in `.claude/worktrees/` and one untracked session file:
    `white-whale:0399441` only, "uncommitted changes or untracked files" (section 1).
  - Rolls happen inside sessions (session AC `stage.sh` `ROLL`), so a promotion falls in exactly that state. AC rolled
    with a manual `docker tag … white-whale:latest`, the path that skips the N4 check (pass 3, R1).
- **Failing scenario:** an operator or a session promotes a build with a tag-less `build-image.sh` from the production
  checkout during a session. The moving tags stay; the hint leads to `switch-image`, and from then on S2 applies.
- **Bounded fix:** count only tracked changes plus untracked files under the build inputs
  (`git status --porcelain -- src native build.rs build_support Cargo.toml Cargo.lock Dockerfile deploy`), or ignore
  `benchmarks/results/` session directories until committed.
- **Test to add:** `tests/test_ww.py` `BuildImage`: an untracked `benchmarks/results/agents/s/run.log` still moves the
  moving tags; an untracked `native/x.cu` does not.

### S2. The documented undo re-splits the two launchers

- **Evidence (verified):**
  - `switch-image` writes the pin to `deploy/.env` (`write_image`, with a history line) and to the bridged file
    (`pin_bridge`).
  - `docs/workstation.md:47`: "Remove that line to follow `white-whale:latest` again", about the bridged file.
  - Probe: after that removal, `tools/ww env --json` resolves `WW_TP2_IMAGE` = `white-whale:abc1234` from
    `deploy/.env`. `model-cli` reads only `~/llm/models/.env`, so it runs `latest`.
  - `restore_production` (`tools/ww up`) and `build-image.sh` (its env-file loop) follow `deploy/.env`.
- **Failing scenario:** S1's fallback pins a sha; later the operator follows the documented undo. `model-cli switch
  white-whale` starts `latest`; every harness restore starts the old sha: the R1 divergence, reversed. A later session
  roll (`docker tag … latest`) reaches only the `model-cli` path.
- **Bounded fix:** a `tools/ww switch-image white-whale:latest` (or `ww unpin`) that removes the line from both files,
  and that command in `docs/workstation.md:47` instead of the manual edit.
- **Test to add:** `tests/test_ww.py`: after `switch-image X` and the undo command, `ww env` resolves
  `white-whale:latest` with no `WW_TP2_IMAGE` line left in either file.

### S3. A refused step after CHAIN=1 leaves production down without a word

- **Evidence (verified, probe T7):**
  - `turn_ttft.sh:229-237` checks `FAULT`, `WW_IMAGE`, `docker`, the image, `require_ww_image` and the key, each
    with `die` / `exit`, before `trap on_exit EXIT`.
  - `STEP=end` passes through the same checks, though it boots nothing.
  - After `STEP=release CHAIN=1` (last line `production: DOWN (CHAIN=1)`), `STEP=release` and `STEP=end` with
    `WW_IMAGE=`: rc 2, 0 restores, empty stdout.
  - The harness README says the next step without `CHAIN=1` restores, and lists `end` as "the restore rule, at once"
    (`benchmarks/harness/README.md:109-110`).
- **Failing scenario:** an agent chains a guard with `CHAIN=1`, then runs `STEP=end` from a new shell without
  `WW_IMAGE` (R3's trigger) or after pruning the image. The step fails; production stays down with no timer and no
  `production:` line; an abandoned session leaves it down (the session T outcome).
- **Bounded fix:** check `WW_IMAGE` and the image only for steps that boot (`boot`, `cold`, `seed`, `guard`); for any
  refusal after `lib.sh` is sourced, apply the restore rule unless a held boot runs (move `trap on_exit EXIT` before
  the checks; `boot_check` already keeps refusals before `stop_production`).
- **Test to add:** `TurnTtftEndOfStep`: `CHAIN=1`, then `STEP=end` with `WW_IMAGE=` restores once and prints
  `production: up`.

### S4. The GPU tests can start on cards production is booting on

- **Evidence (verified, probe):**
  - `test_gpu.sh:206` runs `gpus_free`, then `:207` the wrapper; the wrapper's test phase waits in
    `wait_until_clear tests` until no live protocol line exists (`ww_build.sh:551`, up to `WW_BUILD_MAX_WAIT_S`).
  - A session's driver ends through `restore_at_exit`, whose first act is `measure_clear` (`lib.sh:373`): the
    protocol line goes before `restore_production` starts `tools/ww up` (`warm_bracket.sh:247`).
  - Probe: protocol line live and cards free at the check; then the line goes and the cards turn busy. The target runs
    with `busy=[4242, white-whale (production)]`, rc 0.
- **Failing scenario:** `test_gpu.sh` starts while a session driver runs with the inference cards momentarily free
  (between `stop_production` and the bench engine's CUDA init, or between a session's boots). It waits for the
  session, which ends by restoring production. The GPU tests start within one poll (2 s) as production loads its
  ~322 GiB pack onto the same cards: an OOM in production's boot (`restart: always` loop) or in the tests.
- **Bounded fix:** repeat the GPU check inside the wrapper right before the test phase starts (a
  `WW_BUILD_TEST_GATE` command the wrapper runs after `wait_until_clear tests`), or let `test_gpu.sh` run
  `ww_build.sh --wait-windows`-style waiting for no session first and then `gpus_free` and the target.
- **Test to add:** the S4 probe in `tests/test_harness_measuring.py`: the target must be refused.

## 5. Noted (Low)

- **`trap` function edge cases** (probes T1–T4; no call site in the repo):
  - `trap BODY exit` (lowercase, accepted by the builtin) bypasses the routing and replaces `harness_on_exit`: no
    restore (T1). The function matches `EXIT|0|SIGEXIT` only.
  - `trap BODY EXIT INT TERM` replaces the `exit 130` signal handlers; a `kill -TERM $$` then runs `BODY` and the
    script continues (T2). Pass 3's section 7 says INT / TERM / HUP "stay `exit 130`"; the README line is accurate.
  - A body that chains the current trap (`trap "x; $(…trap -p EXIT…)" EXIT`) names `harness_on_exit`, which then
    runs itself recursively; bounded only by `FUNCNEST` (T3: 9 `production:` lines at `FUNCNEST=12`).
  - Sourcing `lib.sh` again after arming resets `HARNESS_RESTORE_PID` (`lib.sh:96`); a later `trap … EXIT` then
    replaces the handler (T4).
  - In POSIX mode (`bash --posix`, `SHELLOPTS` with `posix`) defining a function named `trap` is fatal: sourcing
    `lib.sh` exits 2 at line 458 (before the pass-3 fix it sourced). Fail-safe (nothing stopped yet); every documented
    run uses `env -u SHELLOPTS`.
  - `trap BODY RETURN` through the function fires as the function returns and is not kept (no use in the harness).
- **`pin_bridge`:** `write_text` truncates and rewrites in place (preserves the mode, not atomic: a full `/home`
  mid-write loses the key line). A read-only or root-owned bridged file ends in a `PermissionError` traceback after
  `deploy/.env` was pinned: half-applied, the R1 split. An `export WW_TP2_IMAGE=…` line is kept beside the new line.
- **`CORES=1 WATCHDOG=0`:** the boot gets `WW_FAULT_EXIT_SECONDS=0` with no watchdog to stop a hung engine; a held
  boot then waits up to `HOLD_MAX_S` (21600 s default). No session uses `WATCHDOG=0`.
- **`warm_bracket.sh:104`** hard-codes `WW_FAULT_EXIT_SECONDS=0` instead of `HANG_CAPTURE_ENV` (two places for one
  value; `test_harness_hang.py` checks both).
- **Chained cleanup in a subshell:** `harness_on_exit` runs the chained body in `( … )`, where `wait $pid` cannot wait
  for the parent's children (pre-existing).
- **Pass-3 Lows:** still open (state-file truncation, postcheck under `set -e`, restorer notes now moot).

## 6. Not checked

- No GPU, no harness driver against Docker, no real hang: the P1 capture with `WW_FAULT_EXIT_SECONDS=0` is
  untested on hardware.
- `build-image.sh` was not run in the production checkout (the worktree guard refuses commands there); S1 rests on
  the files read there and a temporary clone.
- Whether in-flight requests on a hung engine end when it is marked down was read, not measured: `mark_down` only sets
  the state (`src/api/liveness.rs:72-85`), so the clients keep waiting and the watchdog's capture is not raced by the
  driver's own teardown.

## 7. Fixed (2026-12-13, branch `fix/ops-pass4`)

Rule for this round: the image-tag and pin rules caused findings in three passes in a row because each fix added a
condition. Each is now one explicit rule, and the conditions are gone. The rules' one place:
[Operate, Image selection](../operate.md#image-selection).

| Rule | Now |
|---|---|
| Tag | `white-whale:latest` (and the alias) moves only with `LATEST=1`, from any checkout. Otherwise a build is `white-whale:<sha7>` (or its TAG) and nothing else |
| Pin | `WW_TP2_IMAGE` lives in one file: the bridged env file (`WW_ENV_FILE`) when there is one, else `deploy/.env`. Only `tools/ww switch-image <image>`, `switch-image latest` (`ww unpin`) and `rollback` change it |

| Finding | Change | Removed |
|---|---|---|
| S1 | `deploy/build-image.sh` applies the tag rule; prints the two ways to run a build; a dirty checkout only warns and names the paths; a pin is named, never a reason | Clean-checkout, production-checkout, follows-latest and selected-name conditions; `FORCE`; `WW_PROD_REPO` from the env files |
| S2 | `tools/ww` writes one pin file atomically, refuses before any change, refuses a `deploy/.env` pin next to a bridge; `status` / `env` name the pin's source | The double write (`write_image` + `pin_bridge`); the hand edit in `docs/workstation.md` |
| S3 | `turn_ttft.sh` installs its `EXIT` trap before every check; a refused step prints the `production:` line and never stops or starts production; `STEP=end` needs no image and restores even when refused | The `exec` of `report`; the pre-trap `die` paths; the restore after an in-step refusal (no held boot, ...) |
| S4 | `restore_at_exit` removes the protocol line last; the GPU check runs as the wrapper's test gate, after its session wait | The GPU check before the wrapper call |

### S1 details

- Without `LATEST=1` the build prints `LATEST=1 deploy/build-image.sh <mode>` (production follows `latest`) and
  `tools/ww switch-image white-whale:<sha7>` (a pin).
- A dirty checkout prints one warning with up to 20 changed or untracked paths (the image carries them under HEAD's
  revision label).
- A pin in the env files or the shell adds a note (`tools/ww switch-image latest` to follow `latest`).
- `LATEST` other than empty, 0 or 1 is refused.

### S2 details

- `pin_file`: the bridge from the shell or from `deploy/.env`'s `WW_ENV_FILE` line, else `deploy/.env`.
- Atomic rewrite: temp file in the same directory, fsync, rename; mode and other lines kept, owner kept as root,
  symlinks resolved. History lines live in the pin file; `rollback` consumes them there.
- Refused before any change: a root-owned file (non-root caller), a read-only file, a directory without write access,
  a missing bridged file. No traceback.
- A `WW_TP2_IMAGE` line in `deploy/.env` next to a `deploy/.env` bridge: `up`, `env`, `switch-image`, `unpin` and
  `rollback` refuse with one stderr line that names both values and the fix; `status` shows `pin  CONFLICT: …`.
- `status` prints `pin  <image> from <file>` (or `none: follows white-whale:latest`); `env` adds `image pin` and
  `pin_file`.
- Docs: `docs/operate.md` (Image selection), `docs/setup.md`, `docs/workstation.md`, `README.md`, `AGENTS.md` (image
  rules; a "roll production" row in the benchmarking rules), `CONTRIBUTING.md`, `tools/configuration.toml`.

### S3 details

- Argument errors are collected and reported after the trap.
- A refused step (exit 2) or `report` that stopped nothing changes nothing: no stop, no restore (another session may
  hold production down). After a `CHAIN=1` step (`<out>/CHAIN-DOWN`, removed once production runs) its last line is
  `production: DOWN (CHAIN=1 from the previous step)`; otherwise `production: up|DOWN`.
- Without `WW_BENCH_OUT` a refused step prints production's state from a read-only `docker ps` and writes nothing.
- `STEP=end` skips the image checks and applies the restore rule even when refused (without `WW_BENCH_OUT` its
  `restore.log` goes to `$TMPDIR/turn_ttft-refused.*`).
- Before this fix an in-step refusal (`STEP=g1` with no held boot) applied the restore rule. A first version of this
  fix extended that to every refusal. See "Incident" below.

### S4 details

- `lib.sh`: `measure_close_windows` (windows only); `restore_at_exit` closes the windows, decides and restores, then
  removes the protocol line; `turn_ttft.sh` `on_exit` the same.
- `tools/ww_build.sh`: `WW_BUILD_TEST_GATE` runs after `wait_until_clear tests`, right before the tests (also in a
  nested call); a non-zero exit ends the wrapper with that status.
- `tools/test_gpu.sh`: every target runs with `WW_BUILD_NO_FREEZE_TESTS=1` and its GPU-free check
  (`test_gpu.sh --gpus-free`) as the gate.

### Tests

| File | Cases |
|---|---|
| `tests/test_ww.py` `BuildImage` | Sha only without `LATEST=1` (clean, production, non-production, pinned); `LATEST=1` moves from any checkout and with a TAG; `LATEST=yes` refused; untracked session results, untracked `native/new.cu` and a modified file only warn; pins named, never a reason |
| `tests/test_ww.py` `Images` | Switch and rollback (new inode, mode kept, no temp file); `latest` / `white-whale:latest` / `unpin`; the bridged file (via a symlink) as pin file, `deploy/.env` untouched, key never printed, `status` pin line; a shell bridge; the four refusals; both files pinned: five commands refuse with one line |
| `tests/test_ww.py` `Env` | Resolution: shell, then pin file, then `white-whale:latest`, with and without a bridge |
| `tests/test_harness_restore.py` `TurnTtftEndOfStep` | After `CHAIN=1`: refused steps and `report` print `DOWN (CHAIN=1 from the previous step)`, 0 restores; with production down for another reason three refused steps restore nothing; `STEP=end` without `WW_IMAGE` restores once; a refused `STEP=end` restores once |
| `tests/test_turn_ttft.py` | The real-mode refusal without `WW_BENCH_OUT` ends with a `production:` line |
| `tests/test_harness_measuring.py` | A session driver (real `lib.sh`) ends while `test_gpu.sh` waits: the gate sees production on the cards and refuses, no test runs (fails with the old marker order); the pass-3 R5 case now ends at the gate |
| `tests/test_names.py` | Dry runs on the real checkout follow the tag rule |

Checks run for the fix:

| Command | Result |
|---|---|
| `bash -n` on the five changed scripts; `ast.parse` of `tools/ww` | clean |
| `python3 -m unittest discover -s tests -p "test_*.py"` | `Ran 491 tests`, `OK (skipped=5)` |
| `check_links.py`, `check_names.py`, `gen_configuration.py --check`, `gen_notes_index.py --check` | clean |

- CPU stub tests and no real build; one unintended production start by a test (Incident, below).
- Migration on the workstation: if the production checkout's `deploy/.env` still carries `WW_TP2_IMAGE` next to its
  bridge, `tools/ww up` (and so every harness restore) refuses until the line is deleted. Checked at 19:40: the
  production checkout's `deploy/.env` and its bridged file carry no `WW_TP2_IMAGE` line: nothing to migrate.

### Incident during the fix (2026-12-13, 19:35)

- A first version of the S3 change applied the restore rule to every refused step. The CPU suite's
  `tests/test_turn_ttft.py` `test_real_run_requires_the_session_dir` runs a real-mode `STEP=g1` without
  `WW_BENCH_OUT` and without stubs, so it ran the production checkout's `tools/ww up` at 19:35:02.
- Session AD was booting its stage X engine (19:34:42). That boot ended "server exited during boot" at 19:37:22 (hold
  rc 3; AD moved the rest of its queue to `queue.held` and wrote `ATTENTION`). Production's first boot failed with
  CUDA out of memory on device 1, restarted, and was healthy at about 19:39.
- The test process was killed at 19:37, after `compose up` had already run. No other test reaches production.
- The final rule (S3 details above): a refused step never stops or starts production. The test now asserts the
  read-only `production:` line, and `test_a_refused_step_never_starts_production` covers the case.
