#!/usr/bin/env bash
# ww_build.sh: the one way to run cargo and image builds on the benchmark workstation (agents and people).
#
# Usage: tools/ww_build.sh [--dry-run] [--] COMMAND [ARGS...]
#        tools/ww_build.sh --status
#        tools/ww_build.sh --wait-windows
#   e.g. tools/ww_build.sh cargo test --release --locked --features recipe-prefill,flashinfer-prefill
#        tools/ww_build.sh deploy/build-image.sh host white-whale:<sha>
#   tools/test_all.sh: run it directly (env -u SHELLOPTS bash tools/test_all.sh); its cargo steps use this wrapper,
#   and a wrapped run would freeze its test steps too.
#   --dry-run       print the decisions and the command line, run nothing (no locks, no clean)
#   --status        one line each: open measurement windows, protocol drivers, blocking containers, the old lock,
#                   builds, orphaned builds
#   --wait-windows  wait until no timed window (or pre-protocol session) holds builds, then exit 0 (exit 2 after
#                   WW_BUILD_MAX_WAIT_S); tools/test_all.sh calls it before its timing-sensitive steps
#
# What it does (AGENTS.md "Build and test", benchmarks/harness/README.md "Builds beside a GPU session"):
#   1. Memory cap: COMMAND runs in a transient user scope (systemd-run --user --scope) in ww-build.slice, with
#      MemoryHigh / MemoryMax on the scope and on the slice (the slice caps concurrent builds together), nice 10, the
#      CPUs WW_BUILD_CPUS (AllowedCPUs, plus taskset: this host's user manager has no cpuset controller), env -u
#      SHELLOPTS and CARGO_BUILD_JOBS.
#   2. Measurement-aware: it never runs while a benchmark is in a timed window. The harness marks a window with
#      WW_MEASURING_FILE (lib.sh measure_begin / measure_end, tools/ww_measure.py); the wrapper polls every
#      WW_BUILD_POLL_S and freezes its scope (cgroup v2 freezer: systemctl --user freeze; fallback cgroup.freeze, then
#      SIGSTOP / SIGCONT of the process group) while a window is open, and thaws WW_BUILD_THAW_GRACE_S after the last
#      one closed. measure_begin waits until every build reports frozen, so no build overlaps a window.
#      - A window held by one of the wrapper's own ancestors (a session script that runs a build inside its
#        `ww_measure.py run` window) protects the build's own caller, not a measurement: it neither delays nor freezes
#        the build (logged once; ops review pass 2, N7).
#      - A wait is bounded: after WW_BUILD_MAX_WAIT_S the wrapper gives up with exit 2 and the reason.
#   3. Test runs are not frozen (ops review pass 2, N8): a freeze stops the test threads but not their clocks, so a
#      wall-clock timeout fails after the thaw. `cargo test` (without --no-run) runs in two phases when
#      WW_BUILD_NO_FREEZE_TESTS=1 (default): `cargo test --no-run` with the same options (a build: frozen in windows),
#      then the tests themselves, never frozen. The test phase starts only when no GPU session is in progress at all
#      (ops review pass 3, R5): no open window, no live protocol driver (WW_MEASURING_PROTOCOL; a gap between two
#      windows of a session does not count), no pre-protocol session; bounded by WW_BUILD_MAX_WAIT_S. A session that
#      starts during the tests is logged; its first window waits up to WW_MEASURE_ACK_S for them. A driver removes its
#      protocol line only once production is up or known DOWN (lib.sh restore_at_exit), so the wait also covers
#      production's boot at a session's end; then WW_BUILD_TEST_GATE runs (ops review pass 4, S4).
#   4. Backward compatibility: while a container of WW_BUILD_BLOCK_CONTAINERS runs and no driver that marks its
#      windows is running (WW_MEASURING_PROTOCOL has no live entry; lib.sh writes one at driver start), it waits /
#      freezes as before the protocol. While another process holds the old lock WW_BUILD_LOCK exclusively, it waits;
#      during the build it holds that lock shared, so sessions that still take it exclusively wait for the build.
#   5. Shared target directory: CARGO_TARGET_DIR=WW_BUILD_TARGET, so worktrees reuse each other's compiled
#      dependencies. Cargo decides freshness by file times, and two checkouts at different paths share one artefact
#      key: a checkout whose files are older than another checkout's build would get that build's binary. So when the
#      checkout that builds differs from the one that built last (path, and not the same clean commit), the wrapper
#      runs `cargo clean -p` for the workspace's own packages first; dependencies stay. One build at a time per
#      target directory (an exclusive lock for the whole COMMAND, so build-image.sh copies its own binary).
#      The checkout is the one COMMAND builds (ops review pass 2, N5): the directory of a `--manifest-path`, else the
#      repository of the first `*.sh` argument (deploy/build-image.sh changes to its own root), else the working
#      directory.
#   6. A killed wrapper does not orphan its build (ops review pass 2, N6): a watchdog (its own session; in scope mode
#      its own scope, so a kill of the caller's cgroup misses it) waits for the wrapper. When the wrapper dies without
#      its exit trap (SIGKILL, systemd-oomd), the watchdog thaws and stops the build and frees the locks, and logs it
#      to WW_BUILD_STATE_DIR.orphans.log. Backstop: --status lists orphaned builds, the next wrapper stops them.
#   Limit: work the Docker daemon does (deploy/build-image.sh source compiles inside BuildKit) runs outside the scope:
#   neither capped nor frozen. Use `host` mode on the workstation.
#
# Environment (defaults in brackets):
#   WW_BUILD_MEM_HIGH [24G]  WW_BUILD_MEM_MAX [32G]  WW_BUILD_CPUS [12-23,36-47] (empty: no CPU restriction)
#   WW_BUILD_NICE [10]  CARGO_BUILD_JOBS [8]
#   WW_BUILD_TARGET [$HOME/.cache/white-whale-target]: shared CARGO_TARGET_DIR. Empty: the checkout's own target/ (no
#     sharing, no source guard, no target lock). When unset and the caller sets CARGO_TARGET_DIR, that one is used.
#   WW_FLASHINFER_DIR: when unset, the WW_FLASHINFER_DIR line of deploy/.env (the checkout, else its main worktree),
#     else $HOME/.cache/flashinfer-946200de-handoff when it exists
#   WW_BUILD_SCOPE [1]: 0 = no systemd scope (nice + taskset only; frozen with SIGSTOP)
#   WW_MEASURING_FILE [/tmp/ww-measuring]  WW_MEASURING_PROTOCOL [/tmp/ww-measuring-protocol]
#   WW_BUILD_LOCK [/tmp/ww-cargo.lock] (the pre-wrapper lock; honoured for a transition period)
#   WW_BUILD_BLOCK_CONTAINERS ["white-whale-bench dsv41-flash-exl3"]  WW_BUILD_STATE_DIR [/tmp/ww-build.d]
#   WW_BUILD_POLL_S [2]  WW_BUILD_STATUS_S [60] (status line interval while waiting or frozen)
#   WW_BUILD_THAW_GRACE_S [10]  WW_BUILD_DOCKER [docker]
#   WW_BUILD_SLICE [ww-build.slice]
#   WW_BUILD_MAX_WAIT_S [7200]: longest wait before a start (0: no limit)
#   WW_BUILD_NO_FREEZE_TESTS [1]: 0 = a `cargo test` runs as one freezable build
#   WW_BUILD_TEST_GATE: a shell command run after the test phase's wait and right before the tests (two-phase `cargo
#     test` only); a non-zero exit ends the wrapper with that status (tools/test_gpu.sh: its GPU-free check)
#   WW_BUILD_TEST_LOCK: a lock file taken (flock -n, exclusive) after the test phase's wait and before the test gate, held
#     until the tests end (two-phase `cargo test` only). Held by another process: exit 75, the tests never start. The
#     harness's reentrant rule (tools/ww_env.sh ww_gpu_lock): a lock the caller already holds on an inherited descriptor
#     (`flock FILE tools/test_gpu.sh`, a session's WW_GPU_LOCK_FD) or held by an ancestor (the kernel's lock table) counts as taken.
#     tools/test_gpu.sh passes WW_GPU_LOCK (default /tmp/ds4-gpu-job.lock), the GPU job lock every harness boot holds
#     (lib.sh server_up / stop_production; ops review pass 5, T3 and pass 6, U1 / U2: GPU tests never start while a
#     harness engine runs or between a session's boots while the session holds it)
#   CUDA_VISIBLE_DEVICES (two-phase `cargo test` only; review 2026-12-15, C): unset = the test phase runs with
#     CUDA_VISIBLE_DEVICES= (no GPU visible: a test that would open a CUDA context finds no device); set non-empty and
#     WW_BUILD_TEST_LOCK unset = WW_BUILD_TEST_LOCK defaults to WW_GPU_LOCK (default /tmp/ds4-gpu-job.lock), so
#     GPU-visible tests take the GPU job lock (exit 75 while another job holds it). Set empty: the tests run as asked.
# Exit status: COMMAND's; 130 / 143 when interrupted (the build is stopped first); 2 for a usage error or a wait
# longer than WW_BUILD_MAX_WAIT_S.
# A login SHELLOPTS with onecmd / posix would run only the next line: re-exec without it (one command, on purpose).
case :${SHELLOPTS:-}: in *:onecmd:*|*:posix:*) exec env -u SHELLOPTS bash "$0" "$@" ;; esac
set -uo pipefail
SELF=$(readlink -f -- "$0")
MEAS=${WW_MEASURING_FILE:-/tmp/ww-measuring}
PROTO=${WW_MEASURING_PROTOCOL:-/tmp/ww-measuring-protocol}
LEGACY_LOCK=${WW_BUILD_LOCK:-/tmp/ww-cargo.lock}
STATE_DIR=${WW_BUILD_STATE_DIR:-/tmp/ww-build.d}
ORPHAN_LOG=${STATE_DIR%/}.orphans.log
BLOCK=${WW_BUILD_BLOCK_CONTAINERS-white-whale-bench dsv41-flash-exl3}
POLL=${WW_BUILD_POLL_S:-2}
STATUS_S=${WW_BUILD_STATUS_S:-60}
GRACE=${WW_BUILD_THAW_GRACE_S:-10}
DOCKER=${WW_BUILD_DOCKER:-docker}
MEM_HIGH=${WW_BUILD_MEM_HIGH:-24G}
MEM_MAX=${WW_BUILD_MEM_MAX:-32G}
CPUS=${WW_BUILD_CPUS-12-23,36-47}
NICE=${WW_BUILD_NICE:-10}
JOBS=${CARGO_BUILD_JOBS:-8}
SLICE=${WW_BUILD_SLICE:-ww-build.slice}
MAX_WAIT=${WW_BUILD_MAX_WAIT_S:-7200}
NO_FREEZE_TESTS=${WW_BUILD_NO_FREEZE_TESTS:-1}

say() { echo "ww_build: $(date +%H:%M:%S) $*" >&2; }
die() { echo "ww_build: $*" >&2; exit 2; }
case $MAX_WAIT in ""|*[!0-9]*) die "WW_BUILD_MAX_WAIT_S=$MAX_WAIT: whole seconds (0: no limit)" ;; esac

MODE=run
while [ $# -gt 0 ]; do
    case $1 in
    --dry-run) MODE=dry; shift ;;
    --status) MODE=status; shift ;;
    --wait-windows) MODE=wait; shift ;;
    --watchdog) MODE=watchdog; shift; break ;;   # internal: tools/ww_build.sh --watchdog WRAPPER_PID STATE_FILE
    -h|--help) awk 'NR == 1 { next } /^# A login SHELLOPTS/ { exit } { print }' "$0"; exit 0 ;;
    --) shift; break ;;
    -*) die "unknown option $1 (see --help)" ;;
    *) break ;;
    esac
done
case $MODE in status|wait) ;; *) [ $# -gt 0 ] || die "no command (see --help)" ;; esac
# test_gate: WW_BUILD_TEST_GATE (a shell command line), run right before the test phase, after the wait for the end
# of any GPU session; a non-zero exit ends the wrapper with that status and the tests never start. tools/test_gpu.sh
# passes its GPU-free check (ops review pass 4, S4: the check must follow the wait, which ends when a session's
# driver has restored production).
test_gate() {
    [ -n "${WW_BUILD_TEST_GATE:-}" ] || return 0
    local rc=0
    env -u SHELLOPTS bash -c "$WW_BUILD_TEST_GATE" || rc=$?
    [ $rc = 0 ] && return 0
    say "the test gate refused the test phase (exit $rc): $WW_BUILD_TEST_GATE"
    exit $rc
}
# test_lock: WW_BUILD_TEST_LOCK, taken right before the test gate and held (inherited by the tests) until the wrapper
# and its tests end; a lock another process holds ends the wrapper with exit 75 (ops review pass 5, T3). The same
# mechanism as every harness boot (tools/ww_env.sh ww_gpu_lock; ops review pass 6, U2): a caller that holds the lock
# already (an inherited descriptor: `flock FILE tools/test_gpu.sh`, a session's WW_GPU_LOCK_FD; or an ancestor that
# holds it, by the kernel's lock table) passes it down.
# shellcheck source=ww_env.sh
source "${SELF%/*}/ww_env.sh"
test_lock() {
    local f=${WW_BUILD_TEST_LOCK:-} rc=0
    [ -n "$f" ] || return 0
    ww_gpu_lock "$f" || rc=$?
    case $rc in
    0) [ "$WW_GPU_LOCK_HOW" = taken ] || say "test lock $f: held by the caller ($WW_GPU_LOCK_HOW)"; return 0 ;;
    2) say "cannot open the test lock $f"; exit 75 ;;
    esac
    say "the test lock $f is held by another process (a GPU session or GPU job: $WW_GPU_LOCK_WHY): the tests do not" \
        "start (exit 75)"
    exit 75
}
# test_gpus: the test phase's GPU rule (docs/notes/review-transient-floor-and-draft-pinned-2026-12-15.md, C). The plain
# `tools/ww_build.sh cargo test ...` hides every GPU; a caller that makes GPUs visible takes the GPU job lock, as
# tools/test_gpu.sh does (hiding rather than locking keeps CPU test runs possible during a session that holds the lock
# for hours).
test_gpus() {
    if [ -z "${CUDA_VISIBLE_DEVICES+set}" ]; then
        export CUDA_VISIBLE_DEVICES=
        say "test phase: CUDA_VISIBLE_DEVICES= (no GPU visible to the tests; set it to run them on GPUs under the GPU job lock)"
    elif [ -n "$CUDA_VISIBLE_DEVICES" ] && [ -z "${WW_BUILD_TEST_LOCK:-}" ]; then
        WW_BUILD_TEST_LOCK=${WW_GPU_LOCK:-$WW_GPU_LOCK_DEFAULT}
        say "test phase: CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES: the tests see GPUs, so they take the GPU job lock" \
            "$WW_BUILD_TEST_LOCK"
    fi
}
# Nested call (a test suite run through this wrapper calls it again per cargo step): the outer build's scope,
# locks and freezing already cover it.
if [ -n "${WW_BUILD_INSIDE:-}" ] && [ -d "/proc/$WW_BUILD_INSIDE" ]; then
    [ $MODE = run ] && { test_lock; test_gate; exec "$@"; }
    [ $MODE = wait ] && exit 0
fi

# ------------------------------------------------------------------------------------- marker files
# A marker file holds one line per holder: `pid=<pid> session=<name> label=<label> ... since=<time>`
# (benchmarks/harness/lib.sh measure_begin, tools/ww_measure.py). A line counts while its pid lives, so a driver
# killed with SIGKILL leaves a stale line that is ignored. Lines with build=<this wrapper's pid> come from a harness
# run inside this very build (a test suite): they never freeze it.
alive_pid() { [ -n "$1" ] && [ -d "/proc/$1" ] && [ "$(sed 's/.*) //' "/proc/$1/stat" 2>/dev/null | cut -d' ' -f1)" != Z ]; }
live_lines() { # live_lines FILE: the lines of FILE whose pid lives (and that are not from inside this build)
    [ -f "$1" ] || return 0
    local line pid
    while IFS= read -r line; do
        pid=$(sed -n 's/^pid=\([0-9]*\).*/\1/p' <<< "$line")
        alive_pid "$pid" || continue
        [[ " $line " == *" build=$$ "* ]] && continue
        echo "$line"
    done < "$1"
}
field() { sed -n "s/.*\\b$2=\\([^ ]*\\).*/\\1/p" <<< "$1"; }
running_blockers() { # the WW_BUILD_BLOCK_CONTAINERS that run
    [ -n "$BLOCK" ] || return 0
    command -v "$DOCKER" >/dev/null 2>&1 || return 0
    local names c
    names=$("$DOCKER" ps --format '{{.Names}}' 2>/dev/null) || return 0
    for c in $BLOCK; do grep -qx -- "$c" <<< "$names" && echo "$c"; done
}
# The wrapper's ancestors (parent pids up to init): a window one of them holds is the build's own caller's (N7).
ANCESTORS=" "
_p=$PPID; _n=0
while [ -n "$_p" ] && [ "$_p" -gt 1 ] 2>/dev/null && [ $_n -lt 64 ]; do
    ANCESTORS="$ANCESTORS$_p "
    _p=$(sed 's/.*) //' "/proc/$_p/stat" 2>/dev/null | cut -d' ' -f2); _n=$((_n + 1))
done
unset _p _n
own_line() { [[ $ANCESTORS == *" $(field "$1" pid) "* ]]; }
own_windows() { # the live windows held by an ancestor of this wrapper
    local l
    while IFS= read -r l; do own_line "$l" && echo "$l"; done < <(live_lines "$MEAS")
}
OWN_SEEN=""
note_own() { # log (once per window) that an ancestor's window does not hold this build
    local o; o=$(own_windows | head -1)
    if [ -n "$o" ] && [ "$o" != "$OWN_SEEN" ]; then
        say "inside the timed window $(field "$o" label) of its own caller (pid $(field "$o" pid), session" \
            "$(field "$o" session)): that window protects this build's caller, not a measurement; not held by it"
    fi
    OWN_SEEN=$o
}
# reason: why a build must not run now (empty: it may run)
reason() {
    local m="" l c
    while IFS= read -r l; do own_line "$l" && continue; m=$l; break; done < <(live_lines "$MEAS")
    if [ -n "$m" ]; then
        echo "measuring: session $(field "$m" session) window $(field "$m" label) (pid $(field "$m" pid))"; return
    fi
    c=$(running_blockers | head -1)
    if [ -n "$c" ] && [ -z "$(live_lines "$PROTO" | head -1)" ]; then
        echo "container $c is up and no running driver marks its timed windows (pre-protocol session)"
    fi
}
# test_reason: why the unfrozen test phase must not start now: reason, or a live protocol driver (a GPU session in
# progress, also between its windows) that is not one of the wrapper's own callers
test_reason() {
    local why l
    why=$(reason); [ -n "$why" ] && { echo "$why"; return; }
    while IFS= read -r l; do
        own_line "$l" && continue
        echo "a GPU session is in progress: driver $(field "$l" driver) (pid $(field "$l" pid), session" \
             "$(field "$l" session)); the unfrozen tests wait for its end"
        return
    done < <(live_lines "$PROTO")
}
legacy_held() { [ -e "$LEGACY_LOCK" ] && ! flock -n -s "$LEGACY_LOCK" true 2>/dev/null; }

# ------------------------------------------------------------------------------------- orphaned builds
# A state file (WW_BUILD_STATE_DIR/<wrapper pid>) records the running phase: unit, process group, scope mode.
build_alive() { # build_alive UNIT PGID SCOPE
    [ -n "$2" ] && kill -0 -- "-$2" 2>/dev/null && return 0
    [ "$3" = 1 ] && [ -n "$1" ] && systemctl --user is-active -q "$1.scope" 2>/dev/null && return 0
    return 1
}
stop_build() { # stop_build UNIT PGID SCOPE: thaw, SIGTERM, SIGKILL after 10 s (scope and process group)
    local u=$1 g=$2 sc=$3 cg i
    if [ "$sc" = 1 ] && [ -n "$u" ]; then
        systemctl --user thaw "$u.scope" >/dev/null 2>&1
        cg=$(systemctl --user show -p ControlGroup --value "$u.scope" 2>/dev/null)
        [ -n "$cg" ] && echo 0 > "/sys/fs/cgroup$cg/cgroup.freeze" 2>/dev/null
        systemctl --user kill --signal=SIGTERM "$u.scope" >/dev/null 2>&1
    fi
    if [ -n "$g" ]; then kill -CONT -- "-$g" 2>/dev/null; kill -TERM -- "-$g" 2>/dev/null; fi
    for i in $(seq 1 20); do build_alive "$u" "$g" "$sc" || return 0; sleep 0.5; done
    [ "$sc" = 1 ] && [ -n "$u" ] && systemctl --user kill --signal=SIGKILL "$u.scope" >/dev/null 2>&1
    [ -n "$g" ] && kill -KILL -- "-$g" 2>/dev/null
    return 0
}
orphans() { # orphans: "FILE|LINE" of state files whose wrapper is gone (killed without its exit trap)
    local f l
    for f in "$STATE_DIR"/*; do
        [ -f "$f" ] || continue
        l=$(head -1 "$f" 2>/dev/null)
        alive_pid "$(field "$l" pid)" && continue
        echo "$f|$l"
    done
}
reap_orphans() { # the next wrapper's backstop for a watchdog that died too
    local o f l u g sc
    while IFS= read -r o; do
        f=${o%%|*}; l=${o#*|}; u=$(field "$l" unit); g=$(field "$l" pgid); sc=$(field "$l" scope)
        if build_alive "$u" "$g" "$sc"; then
            say "stopping an orphaned build: wrapper $(field "$l" pid) is gone (unit $u, process group $g)"
            stop_build "$u" "$g" "$sc"
            echo "$(date -Is) wrapper $(field "$l" pid) gone; build stopped by wrapper $$: unit $u, process group $g" \
                >> "$ORPHAN_LOG" 2>/dev/null
        fi
        rm -f "$f" 2>/dev/null
    done < <(orphans)
}
if [ $MODE = watchdog ]; then
    W=${1:?} F=${2:?}
    while alive_pid "$W"; do sleep 1; done
    [ -f "$F" ] || exit 0   # the wrapper ended through its exit trap: it handled its build
    l=$(head -1 "$F" 2>/dev/null); u=$(field "$l" unit); g=$(field "$l" pgid); sc=$(field "$l" scope)
    if build_alive "$u" "$g" "$sc"; then
        stop_build "$u" "$g" "$sc"
        echo "$(date -Is) wrapper $W died ($(field "$l" state)); its watchdog stopped the build: unit $u, process" \
             "group $g" >> "$ORPHAN_LOG" 2>/dev/null
    fi
    rm -f "$F"
    exit 0
fi

if [ $MODE = status ]; then
    echo "measurement windows ($MEAS): $(live_lines "$MEAS" | sed 's/ since=.*//' | paste -sd';' - | sed 's/^$/none/')"
    echo "protocol drivers ($PROTO): $(live_lines "$PROTO" | sed 's/ since=.*//' | paste -sd';' - | sed 's/^$/none/')"
    echo "blocking containers up: $(running_blockers | paste -sd' ' - | sed 's/^$/none/')"
    echo "old lock $LEGACY_LOCK: $(legacy_held && echo 'held (builds wait)' || echo free)"
    r=$(reason); echo "builds now: ${r:-may run}"
    shopt -s nullglob; n=0
    for f in "$STATE_DIR"/*; do
        l=$(head -1 "$f"); alive_pid "$(field "$l" pid)" || continue
        echo "build: $l"; n=$((n + 1))
    done
    [ $n = 0 ] && echo "builds: none"
    while IFS= read -r o; do
        l=${o#*|}
        if build_alive "$(field "$l" unit)" "$(field "$l" pgid)" "$(field "$l" scope)"; then
            echo "orphaned build (wrapper gone; the next wrapper stops it): $l"
        fi
    done < <(orphans)
    exit 0
fi

# wait_until_clear 1|0|tests: until no window holds builds (1: and the target and old locks are taken; tests: and no
# GPU session is in progress, test_reason); bounded by WW_BUILD_MAX_WAIT_S (exit 2)
wait_until_clear() {
    local why now t_wait last=0
    t_wait=$(date +%s)
    while true; do
        note_own
        if [ "$1" = tests ]; then why=$(test_reason); else why=$(reason); fi
        if [ -z "$why" ]; then
            if [ "$1" != 1 ]; then break
            elif [ "${SHARED:-0}" = 1 ] && ! flock -n -x 8; then why="another build uses the target directory $TARGET"
            elif ! flock -n -s 9; then
                [ "${SHARED:-0}" = 1 ] && flock -u 8
                why="the old build lock $LEGACY_LOCK is held"
            else break; fi
        fi
        now=$(date +%s)
        if [ "$MAX_WAIT" -gt 0 ] && [ $((now - t_wait)) -ge "$MAX_WAIT" ]; then
            die "gave up after $((now - t_wait)) s of waiting (WW_BUILD_MAX_WAIT_S=$MAX_WAIT): $why. Run it outside" \
                "the session's timed windows, or raise WW_BUILD_MAX_WAIT_S (0: no limit)"
        fi
        if [ $last = 0 ] || [ $((now - last)) -ge "$STATUS_S" ]; then
            say "waiting $(( (now - t_wait) / 60 )) min: $why"; last=$now
        fi
        sleep "$POLL"
    done
    [ $last != 0 ] && say "starting after $(( $(date +%s) - t_wait )) s of waiting"
    return 0
}
if [ $MODE = wait ]; then wait_until_clear 0; exit 0; fi

# ------------------------------------------------------------------------------------- environment
# The checkout COMMAND builds (N5): --manifest-path's directory, else the repository of the first *.sh argument
# that exists, else the working directory.
build_checkout() {
    local a d="" next=0
    for a in "$@"; do
        [ "$a" = -- ] && break
        if [ $next = 1 ]; then d=$(dirname -- "$a"); break; fi
        case $a in --manifest-path) next=1 ;; --manifest-path=*) d=$(dirname -- "${a#--manifest-path=}"); break ;; esac
    done
    if [ -z "$d" ]; then
        for a in "$@"; do case $a in *.sh) [ -f "$a" ] && { d=$(dirname -- "$a"); break; } ;; esac; done
    fi
    ( cd "${d:-.}" 2>/dev/null && { git rev-parse --show-toplevel 2>/dev/null || pwd -P; } ) \
        || git rev-parse --show-toplevel 2>/dev/null || pwd
}
CHECKOUT=$(build_checkout "$@")
flashinfer_default() {
    local f d m
    for d in "$CHECKOUT" "$(git -C "$CHECKOUT" worktree list --porcelain 2>/dev/null | sed -n '1s/^worktree //p')"; do
        f="$d/deploy/.env"; [ -n "$d" ] && [ -f "$f" ] || continue
        m=$(sed -n 's/^WW_FLASHINFER_DIR=//p' "$f" | tail -1 | sed "s/^[\"']//; s/[\"']\$//")
        [ -n "$m" ] && { echo "$m"; return; }
    done
    [ -d "$HOME/.cache/flashinfer-946200de-handoff" ] && echo "$HOME/.cache/flashinfer-946200de-handoff"
}
FLASHINFER=${WW_FLASHINFER_DIR:-$(flashinfer_default)}
if [ "${WW_BUILD_TARGET+set}" = set ]; then TARGET=$WW_BUILD_TARGET
elif [ -n "${CARGO_TARGET_DIR:-}" ]; then TARGET=$CARGO_TARGET_DIR
else TARGET=$HOME/.cache/white-whale-target; fi
[ -z "$TARGET" ] || case $TARGET in /*) ;; *) TARGET=$PWD/$TARGET ;; esac
SHARED=0; [ -n "$TARGET" ] && [ "$TARGET" != "$CHECKOUT/target" ] && SHARED=1

unsets=(-u SHELLOPTS) sets=(CARGO_BUILD_JOBS="$JOBS" WW_BUILD_INSIDE=$$)   # env: every -u before the first NAME=VAL
if [ -n "$TARGET" ]; then sets+=(CARGO_TARGET_DIR="$TARGET"); else unsets+=(-u CARGO_TARGET_DIR); fi
[ -n "$FLASHINFER" ] && sets+=(WW_FLASHINFER_DIR="$FLASHINFER")
inner=(env "${unsets[@]}" "${sets[@]}")
[ -n "$CPUS" ] && command -v taskset >/dev/null 2>&1 && inner=(taskset -c "$CPUS" "${inner[@]}")
command -v ionice >/dev/null 2>&1 && inner=(ionice -c2 -n7 "${inner[@]}")
UNIT=ww-build-$$-$(date +%s)
SCOPE=0
if [ "${WW_BUILD_SCOPE:-1}" = 1 ] && command -v systemd-run >/dev/null 2>&1 \
    && { [ $MODE = dry ] || systemd-run --user --scope -q --slice="$SLICE" -- true >/dev/null 2>&1; }; then
    SCOPE=1
    props=(-p MemoryHigh="$MEM_HIGH" -p MemoryMax="$MEM_MAX")
    [ -n "$CPUS" ] && props+=(-p AllowedCPUs="$CPUS")
else
    [ "${WW_BUILD_SCOPE:-1}" = 1 ] && say "no user systemd scope available: no memory cap; freezing falls back to SIGSTOP"
fi
mk_cmd() { # mk_cmd COMMAND...: CMD = COMMAND in a scope named UNIT, or under nice
    if [ $SCOPE = 1 ]; then
        CMD=(systemd-run --user --scope -q --unit="$UNIT" --slice="$SLICE" "${props[@]}" --nice="$NICE" -- "${inner[@]}" "$@")
    else
        CMD=(nice -n "$NICE" "${inner[@]}" "$@")
    fi
}
mk_cmd "$@"

# Test runs (N8): `cargo [+toolchain] test ...` without --no-run is compiled first (TEST_COMPILE, freezable), then
# run unfrozen.
TEST_COMPILE=()
if [ "$NO_FREEZE_TESTS" = 1 ] && [ "$(basename -- "$1")" = cargo ]; then
    args=("$@"); i=1; sub=""
    while [ $i -lt ${#args[@]} ]; do
        case ${args[i]} in
        --config|-Z|--color|-C) i=$((i + 2)); continue ;;
        +*|-*) ;;
        *) sub=${args[i]}; break ;;
        esac
        i=$((i + 1))
    done
    if [ "$sub" = test ] || [ "$sub" = t ]; then
        TEST_COMPILE=("${args[@]:0:i+1}" --no-run)
        for a in "${args[@]:i+1}"; do
            [ "$a" = -- ] && break
            [ "$a" = --no-run ] && { TEST_COMPILE=(); break; }
            TEST_COMPILE+=("$a")
        done
    fi
fi

# ------------------------------------------------------------------------------------- source guard
source_key() { # path and commit of the checkout; commit "dirty" when it has changes or untracked files
    local c="dirty"
    if [ -z "$(git -C "$CHECKOUT" status --porcelain --untracked-files=all 2>/dev/null | head -1)" ]; then
        c=$(git -C "$CHECKOUT" rev-parse HEAD 2>/dev/null || echo dirty)
    fi
    echo "path=$CHECKOUT commit=$c"
}
guard_decision() { # prints "reuse" or "clean <why>"
    local rec="$TARGET/.ww-source" now last
    now=$(source_key)
    [ -f "$CHECKOUT/Cargo.toml" ] || { echo "reuse (no Cargo.toml in $CHECKOUT)"; return; }
    last=$(head -1 "$rec" 2>/dev/null)
    if [ -z "$last" ]; then
        if [ -d "$TARGET/release" ] || [ -d "$TARGET/debug" ]; then echo "clean (no record of the last checkout)"
        else echo "reuse (empty target directory)"; fi
        return
    fi
    [ "$(field "$last" path)" = "$CHECKOUT" ] && { echo "reuse (same checkout)"; return; }
    [ "$(field "$now" commit)" != dirty ] && [ "$(field "$last" commit)" = "$(field "$now" commit)" ] \
        && { echo "reuse (same clean commit as $(field "$last" path))"; return; }
    echo "clean (last build from $(field "$last" path))"
}
clean_members() {
    local names n
    names=$(cargo metadata --no-deps --format-version 1 --manifest-path "$CHECKOUT/Cargo.toml" 2>/dev/null \
        | python3 -I -c 'import json, sys; print(" ".join(p["name"] for p in json.load(sys.stdin)["packages"]))') \
        || { say "cargo metadata failed: cleaning the whole target directory $TARGET"; rm -rf "${TARGET:?}"/release "${TARGET:?}"/debug; return; }
    for n in $names; do
        CARGO_TARGET_DIR=$TARGET cargo clean -q -p "$n" --manifest-path "$CHECKOUT/Cargo.toml" >/dev/null 2>&1
        CARGO_TARGET_DIR=$TARGET cargo clean -q -p "$n" --release --manifest-path "$CHECKOUT/Cargo.toml" >/dev/null 2>&1
    done
}

if [ $MODE = dry ]; then
    echo "checkout: $CHECKOUT"
    echo "target: ${TARGET:-<checkout>/target}$([ $SHARED = 1 ] && echo " (shared; $(guard_decision))")"
    echo "flashinfer: ${FLASHINFER:-<unset>}"
    echo "scope: $([ $SCOPE = 1 ] && echo "$SLICE MemoryHigh=$MEM_HIGH MemoryMax=$MEM_MAX" || echo none)"
    o=$(own_windows | head -1)
    [ -n "$o" ] && echo "own window: $(field "$o" label) (pid $(field "$o" pid), an ancestor): does not hold this build"
    r=$(reason); echo "now: ${r:-may run}$(legacy_held && echo "; old lock $LEGACY_LOCK held")"
    if [ ${#TEST_COMPILE[@]} -gt 0 ]; then
        echo "test run: compile first (frozen in windows), then the tests unfrozen once no GPU session is in progress"
        if [ -z "${CUDA_VISIBLE_DEVICES+set}" ]; then
            echo "test GPUs: none (the test phase runs with CUDA_VISIBLE_DEVICES=)"
        elif [ -n "$CUDA_VISIBLE_DEVICES" ]; then
            echo "test GPUs: CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES (under the GPU job lock)"
            [ -n "${WW_BUILD_TEST_LOCK:-}" ] || WW_BUILD_TEST_LOCK=${WW_GPU_LOCK:-$WW_GPU_LOCK_DEFAULT}
        fi
        [ -z "${WW_BUILD_TEST_LOCK:-}" ] || echo "test lock (after the wait, held during the tests): $WW_BUILD_TEST_LOCK"
        [ -z "${WW_BUILD_TEST_GATE:-}" ] || echo "test gate (after the wait, before the tests): $WW_BUILD_TEST_GATE"
        mk_cmd "${TEST_COMPILE[@]}"; printf '+'; printf ' %q' "${CMD[@]}"; echo
        UNIT=$UNIT-tests; mk_cmd "$@"
    fi
    printf '+'; printf ' %q' "${CMD[@]}"; echo
    exit 0
fi

# ------------------------------------------------------------------------------------- state + signals
mkdir -p "$STATE_DIR" 2>/dev/null
reap_orphans
STATE_FILE="$STATE_DIR/$$"
STATE=waiting
FREEZE=1
BPID=""
set_state() {
    STATE=$1
    echo "pid=$$ state=$1 unit=$UNIT pgid=$BPID scope=$SCOPE freeze=$FREEZE checkout=$CHECKOUT since=$(date -Is)" \
        > "$STATE_FILE" 2>/dev/null
}
cg_freeze() { # cg_freeze 1|0: freeze or thaw the build
    local v=$1 cg
    if [ $SCOPE = 1 ]; then
        if [ "$v" = 1 ]; then systemctl --user freeze "$UNIT.scope" >/dev/null 2>&1 && return 0
        else systemctl --user thaw "$UNIT.scope" >/dev/null 2>&1 && return 0; fi
        cg=$(systemctl --user show -p ControlGroup --value "$UNIT.scope" 2>/dev/null)
        [ -n "$cg" ] && echo "$v" > "/sys/fs/cgroup$cg/cgroup.freeze" 2>/dev/null && return 0
    fi
    if [ "$v" = 1 ]; then kill -STOP -- "-$BPID" 2>/dev/null; else kill -CONT -- "-$BPID" 2>/dev/null; fi
}
on_signal() {
    local sig=$1
    trap '' INT TERM HUP
    if [ -n "$BPID" ]; then
        say "interrupted: stopping the build"
        [ "$STATE" = frozen ] && cg_freeze 0
        if [ $SCOPE = 1 ]; then systemctl --user kill --signal=SIGTERM "$UNIT.scope" >/dev/null 2>&1; fi
        kill -TERM -- "-$BPID" 2>/dev/null
        local i; for i in $(seq 1 20); do alive_pid "$BPID" || break; sleep 0.5; done
        alive_pid "$BPID" && kill -KILL -- "-$BPID" 2>/dev/null
        wait "$BPID" 2>/dev/null
    fi
    exit "$sig"
}
trap 'rm -f "$STATE_FILE"' EXIT
trap 'on_signal 130' INT
trap 'on_signal 143' TERM
trap 'on_signal 129' HUP

# ------------------------------------------------------------------------------------- wait to start
# Locks: fd 8 = the target directory (exclusive, shared target only), fd 9 = the old lock (shared).
if [ $SHARED = 1 ]; then mkdir -p "$TARGET" || die "cannot create $TARGET"; exec 8>"$TARGET/.ww-build.lock"; fi
{ exec 9>>"$LEGACY_LOCK"; } 2>/dev/null || exec 9>/dev/null
set_state waiting
# The watchdog (N6) inherits fds 8 and 9, so the locks stay held until it has stopped an orphaned build.
if [ $SCOPE = 1 ]; then
    setsid systemd-run --user --scope -q --unit="ww-build-watch-$$-$(date +%s)" --slice="$SLICE" -- \
        bash "$SELF" --watchdog $$ "$STATE_FILE" < /dev/null > /dev/null 2>&1 &
else
    setsid bash "$SELF" --watchdog $$ "$STATE_FILE" < /dev/null > /dev/null 2>&1 &
fi
wait_until_clear 1

# From here a window that opens waits for this build's first freeze (measure_begin's handshake): the monitor loop
# below checks the markers before its first sleep, right after the start.
set_state running
if [ $SHARED = 1 ]; then
    d=$(guard_decision)
    case $d in
    clean*) say "shared target $TARGET: $d; cleaning this workspace's own packages (dependencies stay)"
            clean_members ;;
    esac
    source_key > "$TARGET/.ww-source"
fi

# ------------------------------------------------------------------------------------- run + monitor
# the slice caps every concurrent build together (the 2026-12-09 oomd kill came from two builds' combined pressure)
[ $SCOPE = 1 ] && systemctl --user set-property --runtime "$SLICE" MemoryHigh="$MEM_HIGH" MemoryMax="$MEM_MAX" >/dev/null 2>&1
# run_phase 1|0 COMMAND...: run COMMAND (1: frozen in windows; 0: never frozen, windows only logged); its status
run_phase() {
    FREEZE=$1; shift
    mk_cmd "$@"
    setsid "${CMD[@]}" 8>&- 9>&- &
    BPID=$!
    set_state running
    say "running in $([ $SCOPE = 1 ] && echo "scope $UNIT.scope (MemoryHigh $MEM_HIGH, MemoryMax $MEM_MAX)" || echo "process group $BPID") target ${TARGET:-<checkout>/target}$([ "$FREEZE" = 0 ] && echo ', not frozen (test run)')"
    local clear_at=0 frozen_at=0 last=0 why now warned="" rc
    while alive_pid "$BPID"; do
        note_own
        why=$(reason)
        now=$(date +%s)
        if [ -n "$why" ]; then
            clear_at=0
            if [ "$FREEZE" = 0 ]; then
                [ -n "$warned" ] || say "a timed window opened during the test run (not frozen: WW_BUILD_NO_FREEZE_TESTS): $why"
                warned=1
            elif [ "$STATE" = running ]; then
                cg_freeze 1; set_state frozen; frozen_at=$now; last=$now
                say "frozen: $why"
            elif [ $((now - last)) -ge "$STATUS_S" ]; then
                say "frozen $(( (now - frozen_at) / 60 )) min: $why"; last=$now
            fi
        elif [ "$STATE" = frozen ]; then
            [ $clear_at = 0 ] && clear_at=$now
            if [ $((now - clear_at)) -ge "$GRACE" ]; then
                cg_freeze 0; set_state running
                say "thawed after $((now - frozen_at)) s frozen"
            fi
        fi
        sleep "$POLL"
    done
    wait "$BPID"; rc=$?
    BPID=""
    return $rc
}
if [ ${#TEST_COMPILE[@]} -gt 0 ]; then
    say "test run: compiling first (frozen in windows), then the tests unfrozen once no GPU session is in progress" \
        "(WW_BUILD_NO_FREEZE_TESTS=1)"
    run_phase 1 "${TEST_COMPILE[@]}"; rc=$?
    [ $rc = 0 ] || exit $rc
    UNIT=$UNIT-tests
    set_state waiting
    wait_until_clear tests
    test_gpus   # CUDA_VISIBLE_DEVICES unset: hide the GPUs; set: WW_BUILD_TEST_LOCK defaults to WW_GPU_LOCK
    test_lock   # WW_BUILD_TEST_LOCK: taken after the wait, held until the tests end
    test_gate   # WW_BUILD_TEST_GATE: after the wait and the lock, right before the tests
    run_phase 0 "$@"; exit $?
fi
run_phase 1 "$@"
exit $?
