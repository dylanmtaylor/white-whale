#!/bin/bash
# Shared helpers for the benchmark harness. Source it; do not run it.
#
# Configuration (environment variables):
#   WW_BENCH_OUT     output directory (default: benchmarks/harness/out)
#   WW_ENV_FILE      env file holding the API key: WW_API_KEY, LITELLM_MASTER_KEY or DSV41_API_KEY
#                     (default: the file deploy/.env names in its WW_ENV_FILE line, then deploy/.env;
#                     tools/ww_env.sh ww_env_files); compose reads them (--env-file) for the server's
#                     settings and key, the clients for the key
#   WW_PORT          engine port (default 8001); WW_BASE overrides the whole URL (http://127.0.0.1:$WW_PORT)
#   WW_IMAGE         required when starting a server, e.g. white-whale:latest or white-whale:<sha>
#   WW_PROD_CONTAINER  production container stopped before a run (default: container_name in compose.yml,
#                     white-whale; the pre-rename name dsv41-flash-rust is also stopped if it still runs,
#                     one release cycle)
#   WW_RESTORE_CMD   command run by restore_production (default: $PROD_REPO/tools/ww up, i.e. compose.yml +
#                     deploy/profiles/tp2-prefill.yml with that checkout's env files); output in $OUT/restore.log
#   WW_PROD_REPO     checkout production starts from (its tools/ww, compose files, plans/ and deploy/.env;
#                     default: this checkout when it has deploy/.env, else the main worktree when that one has
#                     deploy/.env and tools/ww, else this checkout). A linked worktree has no deploy/.env (gitignored)
#   WW_SESSION_DIR   session directory holding the production-stopped marker (default: WW_BENCH_OUT; exported, so
#                     nested drivers share their caller's; set one directory for every run of a multi-run session)
#   NO_RESTORE=1     never restore production at the end of the run (restore_at_exit); only an explicit force
#                     (warm_bracket.sh RESTORE_IF_EXPIRED=1 after an expired hold) still restores
#   KEEP=1           leave the harness engine running at the end of a cold-boot driver; production then stays down
#                     (install_restore_trap)
#   WW_GPUS          the two inference GPUs (host indices or UUIDs, default 1,2): compose gives them to the
#                     container; the samplers and GPU-in-use checks query them
#   WW_MEASURING_FILE / WW_MEASURING_PROTOCOL  timed-window and protocol markers read by tools/ww_build.sh
#                     (default /tmp/ww-measuring, /tmp/ww-measuring-protocol; measure_begin below)
#   WW_GPU_LOCK      the GPU job lock (default /tmp/ds4-gpu-job.lock): gpu_lock_take below; server_up and
#                     stop_production take it, reentrant within a session (WW_GPU_LOCK_FD, an inherited descriptor)
# Every driver takes ENV=VAL arguments; they are exported after production.env, so they win.
set -o pipefail
# Test sandbox guard, FIRST (ops review pass 6, U3): WW_TEST_SANDBOX=1 belongs to tests/_sandbox.py, which also sets
# WW_TEST_SANDBOX_DIR to its live directory (deny stubs in bin/, blocked.log). Leaked into a real shell, it made a
# driver stop production and then refuse the restore (tools/ww refuses up / down under it). Refuse the whole run here,
# before anything is stopped or written.
if [ "${WW_TEST_SANDBOX:-}" = 1 ] && ! { [ -n "${WW_TEST_SANDBOX_DIR:-}" ] && [ -f "$WW_TEST_SANDBOX_DIR/blocked.log" ] \
        && [ -d "$WW_TEST_SANDBOX_DIR/bin" ]; }; then
    echo "$(basename "$0"): refused: WW_TEST_SANDBOX=1 is set but no test sandbox is running (it belongs to" \
         "tests/_sandbox.py, tools/test_all.sh and CI): unset WW_TEST_SANDBOX to run for real; nothing was stopped" >&2
    exit 3
fi
HARNESS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HARNESS/../.." && pwd)"
# WW_* names; legacy-prefix exports and ENV=VAL arguments are mapped (one deprecation line each).
# shellcheck source=../../tools/ww_env.sh
source "$REPO/tools/ww_env.sh"; ww_env_import
# Production checkout (WW_PROD_REPO above): a harness run from a linked worktree must not restore production from
# the worktree, where `tools/ww up` refuses (no deploy/.env) and plans/ disappears with the worktree.
PROD_REPO=${WW_PROD_REPO:-$REPO}
if [ -z "${WW_PROD_REPO:-}" ] && [ ! -f "$REPO/deploy/.env" ]; then
    _m=$(git -C "$REPO" worktree list --porcelain 2>/dev/null | sed -n '1s/^worktree //p')
    [ -n "$_m" ] && [ -f "$_m/deploy/.env" ] && [ -x "$_m/tools/ww" ] && PROD_REPO=$_m
    unset _m
fi
OUT="${WW_BENCH_OUT:-$HARNESS/out}"
# Compose --env-file arguments: ww_env_files reversed (later wins), existing files only. Production (tools/ww) uses
# the same files.
ENV_ARGS=()
while IFS= read -r _f; do [ -f "$_f" ] && ENV_ARGS=(--env-file "$_f" "${ENV_ARGS[@]}"); done < <(ww_env_files)
unset _f
PORT="${WW_PORT:-8001}"
BASE="${WW_BASE:-http://127.0.0.1:$PORT}"
# Test sandbox (tests/_sandbox.py): a default URL points at the sandbox's stub server, never at a real engine on 8001
if [ -n "${WW_TEST_SANDBOX_BASE:-}" ] && [ -z "${WW_BASE:-}${WW_PORT:-}" ]; then BASE=$WW_TEST_SANDBOX_BASE; fi
# The harness engine's container (override.yml container_name). Compose service key: white-whale, as in compose.yml;
# the container name differs from production's (white-whale) so the two are never confused.
SERVICE=white-whale-bench
# The harness's own compose project. compose.yml says `name: models` with service white-whale (as does any wrapper
# around it), and compose addresses containers by project + service, so without -p a harness `compose down` would
# remove PRODUCTION and `ww down` would remove the harness engine. Every harness compose call goes through
# compose() below, which always passes -p.
HARNESS_PROJECT=white-whale-bench
# Production containers: WW_PROD_CONTAINER (default: compose.yml's container_name), plus the pre-rename name until
# every host switched (rename note, stage 2; drop dsv41-flash-rust after one release cycle).
PROD_DEFAULT=$(sed -n 's/^ *container_name: *\([^ #]*\).*/\1/p' "$PROD_REPO/compose.yml" | head -1)
PROD_DEFAULT=${PROD_DEFAULT:-white-whale}
PROD_CONTAINERS=("${WW_PROD_CONTAINER:-$PROD_DEFAULT}")
[ "${PROD_CONTAINERS[0]}" = dsv41-flash-rust ] || PROD_CONTAINERS+=(dsv41-flash-rust)
mkdir -p "$OUT" "$OUT/prefix-scratch"
OUT="$(cd "$OUT" && pwd)"; export WW_BENCH_OUT="$OUT"
# Session marker: stop_production records that it stopped production, so a later run of the same session (whose own
# start saw production down) still restores it at its end (restore_at_exit). Nested drivers inherit the export.
export WW_SESSION_DIR="${WW_SESSION_DIR:-$OUT}"
mkdir -p "$WW_SESSION_DIR"
PROD_MARKER="$WW_SESSION_DIR/production-stopped"

# Timed windows (tools/ww_build.sh; README "Builds beside a GPU session"). Builds on the workstation run through
# tools/ww_build.sh, which freezes them while WW_MEASURING_FILE has a live entry, so a build never competes with a
# measurement for CPU, memory bandwidth or disk. Drivers call measure_begin LABEL / measure_end around every timed
# window (client runs whose times, rates or step costs are results), never around boots, primes, identity-only runs,
# image builds or analysis: builds may run there.
#   - One line per process in each marker file: `pid=<pid> session=<name> label=<label> driver=<script> since=<time>`
#     (tools/ww_measure.py writes the same for Python drivers). A line counts while its pid lives, so a killed driver
#     leaves nothing that blocks builds.
#   - Nested-safe: a per-process depth counter; only the outermost begin / end edit the file. measure_end at depth 0
#     and a second measure_clear are no-ops.
#   - measure_begin waits (<= WW_MEASURE_ACK_S, 30 s) until every running build reports frozen (WW_BUILD_STATE_DIR),
#     so the window starts with no build running.
#   - WW_MEASURING_PROTOCOL: a driver (a script in this directory that sources this file) writes a line there at its
#     start; measure_clear (its exit trap, restore_at_exit) removes it. It tells ww_build.sh that the running harness
#     engine's windows are marked. Without a live line, a running harness engine makes builds wait as before.
#   - A line carries build=<pid> when the driver itself runs inside a ww_build.sh build (a test suite): that build
#     ignores it and does not freeze itself.
WW_MEASURING_FILE=${WW_MEASURING_FILE:-/tmp/ww-measuring}
WW_MEASURING_PROTOCOL=${WW_MEASURING_PROTOCOL:-/tmp/ww-measuring-protocol}
_WW_MEASURE_DEPTH=0
# restore-trap state of this process (install_restore_trap); never taken from the environment
HARNESS_RESTORE_ARMED= HARNESS_PREV_EXIT_TRAP= HARNESS_RESTORE_PID=
# _ww_marker FILE add LINE | FILE del: replace / remove this process's line (and drop the lines of dead pids) under
# the file's lock; an empty file is removed.
_ww_marker() {
    local f=$1 op=$2 line=${3:-}
    (
        flock -w 10 7 || exit 0
        tmp="$f.tmp.$$"; : > "$tmp" || exit 0
        if [ -f "$f" ]; then
            while IFS= read -r l; do
                p=${l#pid=}; p=${p%% *}
                [ "$p" = "$$" ] && continue
                [ -n "$p" ] && [ -d "/proc/$p" ] && echo "$l"
            done < "$f" >> "$tmp"
        fi
        [ "$op" = add ] && echo "$line" >> "$tmp"
        if [ -s "$tmp" ]; then mv -f "$tmp" "$f"; else rm -f "$tmp" "$f"; fi
    ) 7>>"$f.lock"
}
_ww_marker_line() { # _ww_marker_line LABEL
    local l=${1:-window} s
    s=$(basename "${WW_SESSION_DIR:-${OUT:-harness}}")
    echo "pid=$$ session=${s// /_} label=${l// /_} driver=$(basename "$0")${WW_BUILD_INSIDE:+ build=$WW_BUILD_INSIDE} since=$(date -Is)"
}
# measure_wait_builds: wait until no build in WW_BUILD_STATE_DIR is in state running (<= WW_MEASURE_ACK_S s).
measure_wait_builds() {
    local dir=${WW_BUILD_STATE_DIR:-/tmp/ww-build.d} t=0 f l p busy
    [ -d "$dir" ] || return 0
    while :; do
        busy=""
        for f in "$dir"/*; do
            [ -f "$f" ] || continue
            l=$(head -1 "$f" 2>/dev/null); p=${l#pid=}; p=${p%% *}
            [ -n "$p" ] && [ "$p" != "${WW_BUILD_INSIDE:-}" ] && [ -d "/proc/$p" ] && [[ " $l " == *" state=running "* ]] && busy=$p
        done
        if [ -z "$busy" ]; then
            [ $t = 0 ] || echo "measure_begin: waited $t s for builds to freeze" >&2
            return 0
        fi
        if [ $t -ge "${WW_MEASURE_ACK_S:-30}" ]; then
            echo "measure_begin: build $busy still running after $t s; measuring anyway (tools/ww_build.sh --status)" >&2
            return 0
        fi
        sleep 1; t=$((t + 1))
    done
}
measure_begin() { # measure_begin LABEL: open a timed window (nested calls only count)
    _WW_MEASURE_DEPTH=$((_WW_MEASURE_DEPTH + 1))
    [ "$_WW_MEASURE_DEPTH" = 1 ] || return 0
    _ww_marker "$WW_MEASURING_FILE" add "$(_ww_marker_line "${1:-window}")"
    measure_wait_builds
    return 0
}
measure_end() { # measure_end: close the window of the matching measure_begin
    [ "$_WW_MEASURE_DEPTH" -gt 0 ] || return 0
    _WW_MEASURE_DEPTH=$((_WW_MEASURE_DEPTH - 1))
    [ "$_WW_MEASURE_DEPTH" = 0 ] && _ww_marker "$WW_MEASURING_FILE" del
    return 0
}
measure_protocol_start() { _ww_marker "$WW_MEASURING_PROTOCOL" add "$(_ww_marker_line protocol)"; }
# measure_close_windows: close every window of this process (its protocol line stays: the session is not over)
measure_close_windows() {
    _WW_MEASURE_DEPTH=0
    _ww_marker "$WW_MEASURING_FILE" del
    return 0
}
# measure_clear: close every window of this process and remove its protocol line (exit traps; restore_at_exit, which
# removes the protocol line only once production's state is decided: ops review pass 4, S4)
measure_clear() {
    measure_close_windows
    _ww_marker "$WW_MEASURING_PROTOCOL" del
    return 0
}
# A driver (a script in this directory) declares the protocol at its start; tests that source this file do not.
if [[ $0 == *.sh ]] && [ "$(basename "$0")" != lib.sh ] && [ "$(cd "$(dirname "$0")" 2>/dev/null && pwd)" = "$HARNESS" ]; then
    measure_protocol_start
    # drivers without an EXIT trap of their own (decode.sh, long_ctx.sh, ...); the others call restore_at_exit
    [ -n "$(trap -p EXIT)" ] || trap measure_clear EXIT
fi

# Machine-setup names Compose interpolates (docs/notes/portability-2026-12-09.md) and the harness exports. They must
# never reach the production stack: restore_production strips them (plus every exported WW_* (or legacy-prefix) flag that
# apply_env or ENV=VAL arguments set), because the shell environment overrides the env files in Compose.
SETUP_VARS=(WW_HOST_PREFIX_DIR WW_PLANS_DIR WW_GPUS WW_PORT WW_MODEL_DIR WW_CUDA_DIR WW_HOST_CUDA_TARGET WW_API_KEY
            WW_TP2_IMAGE WW_EXTRA_COMPOSE WW_RUN_UID WW_RUN_GID WW_CPUEXP_DIR WW_PREFILL_CHUNK RAYON_NUM_THREADS)

# load_key: API_KEY for the clients, resolved as tools/ww_env.sh ww_api_key (WW_API_KEY, LITELLM_MASTER_KEY,
# DSV41_API_KEY; environment, then the files of ww_env_files in turn; empty values skipped).
# No key configured: empty API_KEY (open server, API.md "Auth"), unless the server at $BASE answers an
# unauthenticated GET /v1/models with 401 (a server that is down counts as open: one started from the
# same env files has no key either).
load_key() {
    local k code
    if ! k=$(ww_api_key); then
        code=$(curl -s -o /dev/null -m 5 -w '%{http_code}' "$BASE/v1/models" 2>/dev/null) || true
        if [ "$code" = 401 ]; then
            echo "no API key: the server at $BASE requires one; put WW_API_KEY=<token> in deploy/.env (or in" \
                "the file its WW_ENV_FILE line names), or set WW_ENV_FILE / API_KEY" >&2
            return 1
        fi
        k=""
    fi
    export LITELLM_MASTER_KEY="$k" DSV41_API_KEY="$k" API_KEY="$k"
}

# The engine key never goes on a command line: every process's argv is readable by every user (ps, /proc/<pid>/cmdline)
# for as long as it runs (up to 900 s for a curl). Drivers that call curl run auth_header_file after load_key, then
# ww_curl instead of curl, and auth_cleanup in their EXIT trap (tools/ww_env.sh, sourced above, defines the three:
# the key goes to a private 0600 header file, curl reads it with -H @file). Python clients read the key from the
# environment (API_KEY / WW_API_KEY, tools/ww_env.py), never from an argument. tests/test_harness_keys.py rejects
# the old argv patterns.
# scrub_key FILE...: replace the key in saved outputs with the text $API_KEY (python reads the key from the
# environment, not from its arguments).
scrub_key() {
    [ -n "${API_KEY:-}" ] || return 0
    API_KEY=$API_KEY python3 -I - "$@" <<'PY'
import os, sys
key = os.environ["API_KEY"].encode()
for path in sys.argv[1:]:
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        continue
    if key in data:
        with open(path, "wb") as f:
            f.write(data.replace(key, b"$API_KEY"))
PY
}

compose() {
    # The prefix bind mount does not create its host directory (create_host_path: false).
    [ -z "${WW_HOST_PREFIX_DIR:-}" ] || mkdir -p "$WW_HOST_PREFIX_DIR"
    (cd "$REPO" && docker compose -p "$HARNESS_PROJECT" "${ENV_ARGS[@]}" -f compose.yml -f deploy/profiles/tp2-prefill.yml \
        -f "$HARNESS/override.yml" ${WW_EXTRA_COMPOSE:-} "$@")
}

# apply_env ENV=VAL...: production settings first, then the harness identity pins, then the caller's.
# Identity pin: WW_THINK_STYLE=none. Production injects the terse reasoning instruction (production.env, API.md
# "Reasoning style"), which changes every thinking prompt and so every greedy reference hash (r82, the planning
# hashes, PRIME_REF, NEEDLE_REF, the app fixture); harness servers boot without it so controls stay comparable to
# the stored references. Pass WW_THINK_STYLE=terse as an ENV=VAL argument (or BOOT_ENV / an arm flag) to measure it.
# Identity pin: WW_PREFIX_TURN_STEPS=0. Production runs turn-boundary tail steps since session L (2026-12-11), which
# give multi-turn prompts with an assistant start in their last chunk a new cold schedule: the planning digest becomes
# 04b240a7b7a0 (flag off 61da3309f2d4; the 1214 pack, 1017: c72046787758 / 2bb91304ddcd) and 5 of the 6 coding-prime
# texts change (A1 in warm_bracket.py is flag off).
# Pass WW_PREFIX_TURN_STEPS=1 (turn_ttft.sh arms B / K / I do) to measure production's schedule.
# WW_DEFAULT_MAX_TOKENS= (engine default: the remaining window): harness boots read deploy/.env too, which on the
# workstation caps OpenAI-wire requests without max_tokens at 65536 for its shared clients (docs/workstation.md).
# Identity pin: WW_IDLE_OWN_OUTPUT=0. Production replays its own output since session S (2026-12-12); its end clips give
# multi-turn prompts another cold schedule under turn steps, so BOOT_ENV=WW_PREFIX_TURN_STEPS=1 runs would miss the
# turn1 references (A1_TURN1, planning 04b240a7b7a0). turn_ttft.sh arms E / KE / Es pass it explicitly.
HARNESS_PINS=(WW_THINK_STYLE=none WW_PREFIX_TURN_STEPS=0 WW_IDLE_OWN_OUTPUT=0 WW_DEFAULT_MAX_TOKENS=)
# Hang-capture boots (code review API pass 4, P1): a boot that runs hang/hang_watchdog.sh or arms GPU cores passes
# these. With WW_FAULT_EXIT_SECONDS=0 the engine still marks itself down on a step hang (WW_STEP_HANG_S) or a fault,
# answers /health 503 and refuses admissions, but never exits on its own: its fault exit (about 95 s after a step
# hang) would otherwise end the process in the middle of the watchdog's stacks, GPU core and cuda-gdb. The watchdog's
# `docker stop`, the driver's server_down or the operator stops it. Pass WW_FAULT_EXIT_SECONDS=<s> after these to
# measure the exit itself.
HANG_CAPTURE_ENV=(WW_FAULT_EXIT_SECONDS=0)
# Fatal engine log lines (grep -E; warm_bracket.py FATAL is the same list for the Python drivers, tests/test_harness_hang.py
# keeps them in step). `engine down:` is the engine's own fault line (API.md "Health"), `step hang:` its step-hang reason.
FATAL_RE='error 700|terminating worker|illegal memory|Could not retire|LSE writes|Warp MMU|POISON CHECK FAILED|engine marked unavailable|engine down:|step hang:'
apply_env() {
    set -a; source "$HARNESS/production.env"; set +a
    local pin; for pin in "${HARNESS_PINS[@]}"; do export "$pin"; done
    local kv; for kv in "$@"; do export "$(ww_env_kv "$kv")"; done
    export WW_TP2_IMAGE="${WW_IMAGE:?set WW_IMAGE to the engine image under test}"
    export WW_HOST_PREFIX_DIR="$OUT/prefix-scratch" WW_PLANS_DIR="$REPO/plans"
    export WW_RUN_UID=$(id -u) WW_RUN_GID=$(id -g)
}

# production_env CMD...: run CMD without any harness setting: every SETUP_VARS name and every exported
# WW_* name (and legacy-prefix name) is removed (the production compose would otherwise pick them up over the env
# files). WW_ENV_FILE stays: it names the env files (and the key) production starts with, not a server setting. So do
# the test sandbox's WW_TEST_SANDBOX* names (tests/_sandbox.py): tools/ww refuses up / down under WW_TEST_SANDBOX=1.
# And WW_GPU_LOCK: `tools/ww up` takes the lock this run holds (reentrant: the run is its ancestor), never another
# file; it drops the name before compose (ops review pass 8, W4).
production_env() {
    local unset=(-u SHELLOPTS) n
    for n in "${SETUP_VARS[@]}" $(compgen -e); do
        case $n in WW_ENV_FILE|WW_GPU_LOCK|WW_TEST_SANDBOX|WW_TEST_SANDBOX_*) ;; WW_*|DS4_*) unset+=(-u "$n") ;; *) [[ " ${SETUP_VARS[*]} " == *" $n "* ]] && unset+=(-u "$n") ;; esac  # ww-env: legacy (exported legacy names are stripped too)
    done
    env "${unset[@]}" "$@"
}

# require_ww_image IMAGE: the compose files pass WW_* names only; an image built before the rename
# (no io.whitewhale.env-prefix label) reads the legacy names and would boot on engine defaults.
require_ww_image() {
    local p
    p=$(docker image inspect -f '{{index .Config.Labels "io.whitewhale.env-prefix"}}' "$1" 2>/dev/null) || return 0
    [ "$p" = WW_ ] && return 0
    echo "$1 predates the WW_* env prefix: it would ignore every setting this harness passes. Run the" \
         "pre-rename checkout's own harness instead (git worktree add /tmp/ds4-pre-ww 627e0f7; then" \
         "/tmp/ds4-pre-ww/benchmarks/harness/warm_bracket.sh or its drivers). WT= does not help: it only" \
         "swaps the tools/ checkout (docs/notes/rename-white-whale-2026-12-09.md, Stage 1b)" >&2
    return 1
}

# GPU job lock (ops review pass 6, U1 / U2; pass 7, V1; README "GPU job lock"): one GPU job at a time. Every harness
# boot holds WW_GPU_LOCK: server_up and stop_production take it first, before production is stopped, for every driver;
# drivers that boot otherwise (warm_bracket.sh, vllm_reference.sh) or hold it for a whole session (prefix_grid.sh,
# verify_rows.sh, prefix_share.sh, gate.sh, clear_mode3_hang.sh) call gpu_lock_take themselves. Reentrant within a
# session (tools/ww_env.sh ww_gpu_lock): a descriptor inherited from the caller (WW_GPU_LOCK_FD; a session script's
# `exec 9>>"$WW_GPU_LOCK"; flock 9; export WW_GPU_LOCK_FD=9`), or a process that holds the lock (its descriptor's
# /proc fdinfo shows the FLOCK; ops review pass 8, W5) and is an ancestor of this process, counts as held, so a session takes it once and every driver and
# tools/test_gpu.sh it runs proceeds (the owner line in the file is informational). Held by an unrelated process: the
# run is refused with that process's pid and command name; it stops nothing, takes no harness engine down and
# restores nothing (HARNESS_REFUSED; harness_on_exit, _restore_at_exit).
GPU_LOCK=${WW_GPU_LOCK:-$WW_GPU_LOCK_DEFAULT}
HARNESS_REFUSED=
# gpu_lock_take [WAIT_S]: hold the GPU job lock (wait up to WAIT_S for it), else print the refusal and return 1
gpu_lock_take() {
    ww_gpu_lock "$GPU_LOCK" "${1:-0}" && return 0
    HARNESS_REFUSED=$WW_GPU_LOCK_WHY
    echo "$(date -Is) $(basename "$0") $$: refused: $WW_GPU_LOCK_WHY" >> "$OUT/restore.log"
    echo "$(basename "$0"): refused: $WW_GPU_LOCK_WHY: one GPU job at a time; production and the GPUs were not" \
         "touched (benchmarks/harness/README.md, GPU job lock)" >&2
    return 1
}

# server_up ENV=VAL...: stop production and any previous harness server, start a fresh one, wait
# until it serves (fails if the container exits). Drivers install the restore trap (install_restore_trap) first.
# Restore safety net (ops review pass 2, N1): production is never stopped by a script without the restore rule.
#   - HARNESS_RESTORE_ARMED is set (install_restore_trap, or a driver whose own EXIT handler calls restore_at_exit):
#     nothing to do.
#   - Otherwise, in the script's top-level shell: install_restore_trap, which chains an EXIT trap the script already
#     has (auth_cleanup, a session script's own cleanup; lib.sh's measure_clear is covered by restore_at_exit).
#   - Otherwise (a subshell, whose trap would restore production as soon as the subshell ends): refuse, before
#     production is stopped.
server_up() {
    if [ -z "${HARNESS_RESTORE_ARMED:-}" ] && [ "$BASH_SUBSHELL" != 0 ]; then
        echo "server_up: refusing to stop production in a subshell without the restore trap: call" \
             "install_restore_trap in the script's top-level shell first (benchmarks/harness/README.md, Restore rule)" >&2
        return 1
    fi
    gpu_lock_take || exit 75   # GPU job lock, before the trap and before production is stopped
    [ -n "${HARNESS_RESTORE_ARMED:-}" ] || install_restore_trap
    load_key || return 1
    apply_env "$@"
    require_ww_image "$WW_TP2_IMAGE" || return 1
    stop_production
    compose down --timeout 240 >/dev/null 2>&1 || true
    rm -rf "$OUT/prefix-scratch"/*
    compose up --no-build -d >/dev/null 2>&1 || return 1
    local i
    for i in $(seq 1 400); do
        docker logs "$SERVICE" 2>&1 | grep -q "^serving" && { sleep 3; return 0; }
        docker ps -q -f name="$SERVICE" | grep -q . || { echo "server exited during boot" >&2; return 1; }
        sleep 5
    done
    echo "server did not come up" >&2; return 1
}

# stop_production: stop and remove every production container: `tools/ww down` (compose down of compose.yml's
# project, without any harness setting), then docker stop + rm for any production container still there
# (WW_PROD_CONTAINER, the pre-rename name, a container started from another copy of the compose files).
# A production container that exists is recorded in the session marker (PROD_MARKER) and <out>/restore.log first.
# The GPU job lock comes first (gpu_lock_take; held by another job: exit 75, nothing stopped). A refused `tools/ww down`
# (exit 3, its WW_TEST_SANDBOX=1 belt) ends the run with exit 3 before the docker fallback: production is never
# stopped by a run whose restore `tools/ww up` would refuse too (ops review pass 6, U3).
stop_production() {
    local c seen=() rc=0 err
    gpu_lock_take || exit 75
    for c in "${PROD_CONTAINERS[@]}"; do docker ps -aq -f "name=^$c\$" | grep -q . && seen+=("$c"); done
    if [ ${#seen[@]} -gt 0 ]; then
        echo "$(date -Is) $(basename "$0") $$: stopped ${seen[*]} (out $OUT)" >> "$PROD_MARKER"
        echo "$(date -Is) stop_production: stopping ${seen[*]}; session marker $PROD_MARKER" >> "$OUT/restore.log"
    fi
    err=$(production_env "$PROD_REPO/tools/ww" down 2>&1 >/dev/null) || rc=$?
    if [ "$rc" = 3 ]; then
        HARNESS_REFUSED="tools/ww down refused (exit 3): ${err##*$'\n'}"
        echo "$(date -Is) stop_production: $HARNESS_REFUSED; nothing stopped" >> "$OUT/restore.log"
        echo "$(basename "$0"): refused: \`tools/ww down\` refused (exit 3; WW_TEST_SANDBOX=1?): production was not" \
             "stopped; unset WW_TEST_SANDBOX to run for real" >&2
        exit 3
    fi
    for c in "${PROD_CONTAINERS[@]}"; do
        docker ps -aq -f "name=^$c\$" | grep -q . || continue
        { docker stop -t 240 "$c"; docker rm "$c"; } >/dev/null 2>&1 || true
    done
}

# production_running: true when any production container runs.
production_running() {
    local c
    for c in "${PROD_CONTAINERS[@]}"; do docker ps -q -f "name=^$c\$" | grep -q . && return 0; done
    return 1
}

server_down() { compose down --timeout 240 >/dev/null 2>&1 || true; }
save_log() { docker logs "$SERVICE" > "$OUT/$1.server.log" 2>&1 || true; }

# Kernel-log Xid count (GPU faults); 0 when the journal is not readable.
xid_count() { journalctl -k -b 2>/dev/null | grep -ci xid || true; }

# restore_production: start production again without any harness setting: WW_RESTORE_CMD, default `tools/ww up`
# (compose.yml + deploy/profiles/tp2-prefill.yml, the same env files, waits until healthy).
restore_production() {
    local cmd="${WW_RESTORE_CMD:-$PROD_REPO/tools/ww up}"
    echo "$(date -Is) restore_production: $cmd" >> "$OUT/restore.log"
    # shellcheck disable=SC2086  # WW_RESTORE_CMD is a command line
    production_env $cmd >> "$OUT/restore.log" 2>&1 \
        || echo "restore_production FAILED (exit $?): $cmd; output in $OUT/restore.log" >&2
}

# restore_at_exit [FORCE_REASON]: the end-of-run rule of every harness run (normal exit, error or signal: the drivers'
# EXIT traps call it once their own engine is down). Production is restored (restore_production) when it is not
# running and
#   - FORCE_REASON is given (RESTORE=always; an expired hold with RESTORE_IF_EXPIRED=1), even under NO_RESTORE=1, or
#   - NO_RESTORE=1 is not set and this is the production host: $PROD_REPO/deploy/.env exists, or the run was started
#     with STOP_PRODUCTION=1, or a production container existed during this session (PROD_MARKER, which
#     stop_production writes),
# whatever production's state at the run's start (the old rule, "only when it was up at the start", left production
# down for 2 h 10 min in session T: a later boot of the session found it already down). Decision and outcome go to
# <out>/restore.log; a failed restore writes <out>/RESTORE-FAILED and a stderr line and returns 1.
# Orphaned harness engine (ops review pass 7, V2): a $SERVICE container that still runs once this run holds the lock
# belongs to no live GPU job (a hold killed without its trap), so it goes down (server_down) before production starts;
# one that stays up after that leaves production DOWN with the reason (both engines would bind the port and the cards).
# Markers (ops review pass 4, S4): the timed windows close first; the protocol line (WW_MEASURING_PROTOCOL) goes LAST,
# once production is up or known DOWN, so tools/ww_build.sh's test phase (and tools/test_gpu.sh through it) keeps
# waiting while production boots on the inference cards.
restore_at_exit() {
    local rc=0
    measure_close_windows   # the run is over: no open window
    _restore_at_exit "$@" || rc=$?
    measure_clear           # production is up or known DOWN: the protocol line goes last
    return $rc
}
_restore_at_exit() {
    local force=${1:-} why="" log="$OUT/restore.log"
    _rlog() { echo "$(date -Is) $(basename "$0") $$: $*" >> "$log"; }
    if production_running; then _rlog "end of run: production running, no restore needed"; return 0; fi
    # a refused run touched nothing, and production never starts on cards another GPU job holds (GPU job lock; the
    # wait covers a released hold whose lock outlives its DONE file for a moment)
    if [ -n "$HARNESS_REFUSED" ]; then
        _rlog "end of run: production DOWN, not restored: this run was refused ($HARNESS_REFUSED)"; return 0
    fi
    if ! ww_gpu_lock "$GPU_LOCK" "${WW_GPU_LOCK_RESTORE_WAIT_S:-120}"; then
        _rlog "end of run: production DOWN, not restored: $WW_GPU_LOCK_WHY (that GPU job owns the cards)"
        echo "production not restored: $WW_GPU_LOCK_WHY" >&2
        return 0
    fi
    if [ -n "$force" ]; then why=$force
    elif [ -n "${NO_RESTORE:-}" ] && [ "$NO_RESTORE" != 0 ]; then
        _rlog "end of run: production DOWN, not restored: NO_RESTORE=$NO_RESTORE"; return 0
    elif [ -f "$PROD_REPO/deploy/.env" ]; then why="production host ($PROD_REPO/deploy/.env)"
    elif [ "${STOP_PRODUCTION:-0}" = 1 ]; then why="started with STOP_PRODUCTION=1"
    elif [ -s "$PROD_MARKER" ]; then why="production was stopped earlier in this session ($PROD_MARKER)"
    else
        _rlog "end of run: production DOWN, not restored: not the production host (no $PROD_REPO/deploy/.env," \
              "no STOP_PRODUCTION=1, no production stopped in session $WW_SESSION_DIR)"
        return 0
    fi
    _rlog "end of run: production DOWN, restoring: $why"
    if docker ps -q -f "name=^$SERVICE\$" 2>/dev/null | grep -q .; then
        _rlog "an orphaned harness engine ($SERVICE) runs under no live GPU job (this run holds the lock): taking it down first"
        server_down
        if docker ps -q -f "name=^$SERVICE\$" 2>/dev/null | grep -q .; then
            _rlog "restore outcome: NOT restored, $SERVICE still runs after compose down (take it down by hand:" \
                  "docker compose -p $HARNESS_PROJECT down, then $PROD_REPO/tools/ww up)"
            echo "production not restored: the orphaned harness engine $SERVICE is still running; see $log" >&2
            touch "$OUT/RESTORE-FAILED"
            return 1
        fi
    fi
    restore_production
    if production_running; then _rlog "restore outcome: production running"; return 0; fi
    _rlog "restore outcome: FAILED, production is not running"
    echo "RESTORE FAILED: production is not running (restore it by hand: $PROD_REPO/tools/ww up); see $log" >&2
    touch "$OUT/RESTORE-FAILED"
    return 1
}

# production_postcheck: the last line of every driver, `production: up` or `production: DOWN`, from
# `tools/ww status --json` (container state; production_running when tools/ww is missing or fails); also logged.
production_postcheck() { # production_postcheck [WHY]: WHY in parentheses after `DOWN`
    local st=""
    if [ -x "$PROD_REPO/tools/ww" ]; then
        st=$(production_env "$PROD_REPO/tools/ww" status --json 2>/dev/null | python3 -I -c 'import json, sys
d = json.load(sys.stdin)
print("up" if d.get("state") == "running" or d.get("legacy_containers") else "DOWN")' 2>/dev/null)
    fi
    if [ -z "$st" ]; then if production_running; then st=up; else st=DOWN; fi; fi
    echo "$(date -Is) $(basename "$0") $$: post-check production: $st" >> "$OUT/restore.log"
    [ "$st" = DOWN ] && [ -n "${1:-}" ] && st="DOWN ($1)"
    echo "production: $st"
}

# install_restore_trap: the common end-of-run trap of every driver that can stop production (server_up calls
# stop_production). Drivers install it before server_up / stop_production; server_up installs it itself when the
# script has not armed the rule (top-level shell only; see server_up). On exit (normal, error or signal), in this order:
#   1. background pids in HARNESS_BG_PIDS are killed, auth_cleanup;
#   2. the harness engine goes down (server_down; KEEP=1 leaves a running one up);
#   3. restore_at_exit (the restore rule; NO_RESTORE=1 skips), then production_postcheck prints `production: up|DOWN`
#      as the last line. The driver's exit status is kept.
# Exceptions:
#   - KEEP=1 with the harness engine still running: production is not restored (it would meet the harness engine on
#     the same GPUs and port); restore.log records it and the last line is `production: DOWN`.
#   - Nested: a driver started by another driver that installed this trap (gate.sh runs quality.sh, repro196.sh, ...;
#     WW_RESTORE_OWNER names a live ancestor process) only takes its own engine down. The outer driver restores once
#     at its end, instead of production booting between the phases.
# A previous EXIT trap (a session script's `trap auth_cleanup EXIT`, its own cleanup) is chained, not replaced:
# harness_on_exit runs it first, in a subshell with the run's exit status in $? (its file and process side effects
# apply; an `exit` in it cannot skip the restore). lib.sh's own `measure_clear` trap is dropped (restore_at_exit clears
# the markers). Sets HARNESS_RESTORE_ARMED (not exported: every process decides for itself) and HARNESS_RESTORE_PID.
# After arming, a script adds its own cleanup with harness_at_exit CMD (ops review pass 3, R2: a later `trap … EXIT`
# used to replace harness_on_exit). A `trap BODY EXIT` in the arming shell is routed the same way by the `trap`
# function below: it replaces the script's chained body, never harness_on_exit; `trap - EXIT` drops that body only.
install_restore_trap() {
    if _restore_owner_is_ancestor; then HARNESS_NESTED=1; else HARNESS_NESTED=; export WW_RESTORE_OWNER=$$; fi
    local prev
    prev=$(_exit_trap_body)
    case $prev in ""|measure_clear|harness_on_exit) ;; *) HARNESS_PREV_EXIT_TRAP=$prev ;; esac
    builtin trap harness_on_exit EXIT
    builtin trap 'exit 130' INT TERM HUP
    HARNESS_RESTORE_ARMED=1 HARNESS_RESTORE_PID=$BASHPID
}
# harness_at_exit CMD...: add CMD to the script's cleanup, which harness_on_exit runs before the restore
harness_at_exit() { HARNESS_PREV_EXIT_TRAP="${HARNESS_PREV_EXIT_TRAP:+$HARNESS_PREV_EXIT_TRAP; }$*"; }
# trap: the builtin, except `trap BODY … EXIT` in the shell that ran install_restore_trap (see there). Subshells,
# `trap -p` / `-l` and the other signals of the same call reach the builtin unchanged.
trap() {
    if [ -z "${HARNESS_RESTORE_PID:-}" ] || [ "$BASHPID" != "$HARNESS_RESTORE_PID" ] || [ $# -lt 2 ]; then
        builtin trap "$@"; return
    fi
    local body=$1 s rest=()
    case $body in -p|-l|-P) builtin trap "$@"; return ;; --) shift; body=$1 ;; esac
    shift
    for s in "$@"; do
        case $s in
        EXIT|0|SIGEXIT) case $body in -|"") HARNESS_PREV_EXIT_TRAP= ;; *) HARNESS_PREV_EXIT_TRAP=$body ;; esac ;;
        *) rest+=("$s") ;;
        esac
    done
    [ ${#rest[@]} = 0 ] || builtin trap -- "$body" "${rest[@]}"
}
# _exit_trap_body: the command of the current EXIT trap (empty: none)
_exit_trap_body() {
    local t; t=$(trap -p EXIT)
    [ -n "$t" ] || return 0
    eval "set -- $t"   # trap -- 'BODY' EXIT
    printf '%s' "$3"
}

# _restore_owner_is_ancestor: WW_RESTORE_OWNER is set, is not this process, and is one of its ancestors (a stale value
# exported into an interactive shell, or a finished owner, does not count). Reads parent pids only (tools/ww_env.sh
# _ww_is_ancestor, which the GPU job lock uses too).
_restore_owner_is_ancestor() {
    [ "${WW_RESTORE_OWNER:-}" != "$$" ] && _ww_is_ancestor "${WW_RESTORE_OWNER:-}"
}

harness_on_exit() {
    local rc=$? log="$OUT/restore.log" kept=""
    # The restore runs whatever the script's shell options (ops review pass 3, R2): no errexit, no ERR trap, no
    # nounset, so a failing command below cannot end the handler before the restore.
    set +eEu; builtin trap - ERR EXIT; builtin trap '' INT TERM HUP
    # the script's own cleanup (chained; see install_restore_trap), with the run's status in $?
    [ -z "${HARNESS_PREV_EXIT_TRAP:-}" ] || ( (exit "$rc"); eval "$HARNESS_PREV_EXIT_TRAP" ) || true
    # shellcheck disable=SC2086  # a pid list; finished pids are fine
    [ -z "${HARNESS_BG_PIDS:-}" ] || kill $HARNESS_BG_PIDS 2>/dev/null || true
    auth_cleanup
    # refused (GPU job lock held by another job, `tools/ww down` refused) or not holding the lock: the harness engine
    # that runs, if any, is another job's; take nothing down and restore nothing
    if [ -n "$HARNESS_REFUSED" ] || ! ww_gpu_lock "$GPU_LOCK"; then
        echo "$(date -Is) $(basename "$0") $$: end of run (exit $rc): refused (${HARNESS_REFUSED:-$WW_GPU_LOCK_WHY});" \
             "no engine taken down, production not restored" >> "$log"
        measure_clear
        production_postcheck
        exit "$rc"
    fi
    if [ -n "${KEEP:-}" ] && [ "$KEEP" != 0 ] && docker ps -q -f "name=^$SERVICE\$" 2>/dev/null | grep -q .; then
        kept=1
    else
        server_down
    fi
    if [ -n "${HARNESS_NESTED:-}" ]; then
        echo "$(date -Is) $(basename "$0") $$: end of run (exit $rc): nested under $WW_RESTORE_OWNER, which applies" \
             "the restore rule at its end" >> "$log"
        exit "$rc"
    fi
    if [ -n "$kept" ]; then
        echo "$(date -Is) $(basename "$0") $$: end of run (exit $rc): KEEP=$KEEP left $SERVICE running; production" \
             "not restored (docker compose -p $HARNESS_PROJECT down, then $PROD_REPO/tools/ww up)" >> "$log"
    else
        restore_at_exit || true
    fi
    production_postcheck
    exit "$rc"
}

# harness_bg CMD [ARG...]: the one way the harness starts a background helper (a sampler, a poller, any `while` loop
# beside a run). CMD runs in a subshell that first closes every descriptor above 2 it inherited (tools/ww_env.sh
# ww_close_inherited_fds: never the GPU job lock, so a driver killed by pid leaves no helper holding the lock; ops
# review pass 8, W3); its pid goes to HARNESS_BG_PID and is added to HARNESS_BG_PIDS, which the exit trap kills. CMD
# writes its output itself (the helpers below take a file) or through fds 0-2 of the call. tests/test_harness_restore.py
# checks that no harness script backgrounds a loop with a bare `&`.
harness_bg() {
    ( ww_close_inherited_fds; "$@" ) &
    HARNESS_BG_PID=$!
    HARNESS_BG_PIDS="${HARNESS_BG_PIDS:+$HARNESS_BG_PIDS }$HARNESS_BG_PID"
}

vram_sampler() { # harness_bg vram_sampler <file>: free VRAM of the inference GPUs every 2 s
    while true; do nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits -i "${WW_GPUS:-1,2}" | tr '\n' ' '; echo; sleep 2; done > "$1"
}
