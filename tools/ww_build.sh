#!/usr/bin/env bash
# ww_build.sh: the one way to run cargo and image builds on the benchmark workstation (agents and people).
#
# Usage: tools/ww_build.sh [--dry-run] [--] COMMAND [ARGS...]
#        tools/ww_build.sh --status
#   e.g. tools/ww_build.sh cargo test --release --locked --features recipe-prefill,flashinfer-prefill
#        tools/ww_build.sh deploy/build-image.sh host white-whale:<sha>
#        tools/ww_build.sh bash tools/test_all.sh --quick
#   --dry-run  print the decisions and the command line, run nothing (no locks, no clean)
#   --status   one line each: open measurement windows, protocol drivers, blocking containers, the old lock, builds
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
#   3. Backward compatibility: while a container of WW_BUILD_BLOCK_CONTAINERS runs and no driver that marks its
#      windows is running (WW_MEASURING_PROTOCOL has no live entry; lib.sh writes one at driver start), it waits /
#      freezes as before the protocol. While another process holds the old lock WW_BUILD_LOCK exclusively, it waits;
#      during the build it holds that lock shared, so sessions that still take it exclusively wait for the build.
#   4. Shared target directory: CARGO_TARGET_DIR=WW_BUILD_TARGET, so worktrees reuse each other's compiled
#      dependencies. Cargo decides freshness by file times, and two checkouts at different paths share one artefact
#      key: a checkout whose files are older than another checkout's build would get that build's binary. So when the
#      checkout that builds differs from the one that built last (path, and not the same clean commit), the wrapper
#      runs `cargo clean -p` for the workspace's own packages first; dependencies stay. One build at a time per
#      target directory (an exclusive lock for the whole COMMAND, so build-image.sh copies its own binary).
#   Limit: work the Docker daemon does (deploy/build-image.sh source compiles inside BuildKit) runs outside the scope:
#   neither capped nor frozen. Use `host` mode on the workstation.
#
# Environment (defaults in brackets):
#   WW_BUILD_MEM_HIGH [24G]  WW_BUILD_MEM_MAX [32G]  WW_BUILD_CPUS [12-23,36-47] (empty: no CPU restriction)
#   WW_BUILD_NICE [10]  CARGO_BUILD_JOBS [8]
#   WW_BUILD_TARGET [$HOME/.cache/white-whale-target]: shared CARGO_TARGET_DIR. Empty: the checkout's own target/ (no
#     sharing, no source guard, no target lock). When unset and the caller sets CARGO_TARGET_DIR, that one is used.
#   WW_FLASHINFER_DIR: when unset, the WW_FLASHINFER_DIR line of deploy/.env (this checkout, else the main worktree),
#     else $HOME/.cache/flashinfer-946200de-handoff when it exists
#   WW_BUILD_SCOPE [1]: 0 = no systemd scope (nice + taskset only; frozen with SIGSTOP)
#   WW_MEASURING_FILE [/tmp/ww-measuring]  WW_MEASURING_PROTOCOL [/tmp/ww-measuring-protocol]
#   WW_BUILD_LOCK [/tmp/ww-cargo.lock] (the pre-wrapper lock; honoured for a transition period)
#   WW_BUILD_BLOCK_CONTAINERS ["white-whale-bench dsv41-flash-exl3"]  WW_BUILD_STATE_DIR [/tmp/ww-build.d]
#   WW_BUILD_POLL_S [2]  WW_BUILD_STATUS_S [60] (status line interval while waiting or frozen)
#   WW_BUILD_THAW_GRACE_S [10]  WW_BUILD_DOCKER [docker]
#   WW_BUILD_SLICE [ww-build.slice]
# Exit status: COMMAND's; 130 / 143 when interrupted (the build is stopped first).
# A login SHELLOPTS with onecmd / posix would run only the next line: re-exec without it (one command, on purpose).
case :${SHELLOPTS:-}: in *:onecmd:*|*:posix:*) exec env -u SHELLOPTS bash "$0" "$@" ;; esac
set -uo pipefail
MEAS=${WW_MEASURING_FILE:-/tmp/ww-measuring}
PROTO=${WW_MEASURING_PROTOCOL:-/tmp/ww-measuring-protocol}
LEGACY_LOCK=${WW_BUILD_LOCK:-/tmp/ww-cargo.lock}
STATE_DIR=${WW_BUILD_STATE_DIR:-/tmp/ww-build.d}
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

say() { echo "ww_build: $(date +%H:%M:%S) $*" >&2; }
die() { echo "ww_build: $*" >&2; exit 2; }

MODE=run
while [ $# -gt 0 ]; do
    case $1 in
    --dry-run) MODE=dry; shift ;;
    --status) MODE=status; shift ;;
    -h|--help) sed -n '2,49p' "$0"; exit 0 ;;
    --) shift; break ;;
    -*) die "unknown option $1 (see --help)" ;;
    *) break ;;
    esac
done
[ $MODE = status ] || [ $# -gt 0 ] || die "no command (see --help)"
# Nested call (tools/test_all.sh run through this wrapper calls it again per cargo step): the outer build's scope,
# locks and freezing already cover it.
if [ $MODE = run ] && [ -n "${WW_BUILD_INSIDE:-}" ] && [ -d "/proc/$WW_BUILD_INSIDE" ]; then exec "$@"; fi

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
# reason: why a build must not run now (empty: it may run)
reason() {
    local m c
    m=$(live_lines "$MEAS" | head -1)
    if [ -n "$m" ]; then
        echo "measuring: session $(field "$m" session) window $(field "$m" label) (pid $(field "$m" pid))"; return
    fi
    c=$(running_blockers | head -1)
    if [ -n "$c" ] && [ -z "$(live_lines "$PROTO" | head -1)" ]; then
        echo "container $c is up and no running driver marks its timed windows (pre-protocol session)"
    fi
}
legacy_held() { [ -e "$LEGACY_LOCK" ] && ! flock -n -s "$LEGACY_LOCK" true 2>/dev/null; }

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
    exit 0
fi

# ------------------------------------------------------------------------------------- environment
CHECKOUT=$(git rev-parse --show-toplevel 2>/dev/null || pwd)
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
    cmd=(systemd-run --user --scope -q --unit="$UNIT" --slice="$SLICE" "${props[@]}" --nice="$NICE" -- "${inner[@]}" "$@")
else
    [ "${WW_BUILD_SCOPE:-1}" = 1 ] && say "no user systemd scope available: no memory cap; freezing falls back to SIGSTOP"
    cmd=(nice -n "$NICE" "${inner[@]}" "$@")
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
    r=$(reason); echo "now: ${r:-may run}$(legacy_held && echo "; old lock $LEGACY_LOCK held")"
    printf '+'; printf ' %q' "${cmd[@]}"; echo
    exit 0
fi

# ------------------------------------------------------------------------------------- state + signals
mkdir -p "$STATE_DIR" 2>/dev/null
STATE_FILE="$STATE_DIR/$$"
STATE=waiting
set_state() { STATE=$1; echo "pid=$$ state=$1 unit=$UNIT checkout=$CHECKOUT since=$(date -Is)" > "$STATE_FILE" 2>/dev/null; }
BPID=""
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
t_wait=$(date +%s); last=0
while true; do
    why=$(reason)
    if [ -z "$why" ]; then
        if [ $SHARED = 1 ] && ! flock -n -x 8; then why="another build uses the target directory $TARGET"
        elif ! flock -n -s 9; then
            [ $SHARED = 1 ] && flock -u 8
            why="the old build lock $LEGACY_LOCK is held"
        else break; fi
    fi
    now=$(date +%s)
    if [ $last = 0 ] || [ $((now - last)) -ge "$STATUS_S" ]; then
        say "waiting $(( (now - t_wait) / 60 )) min: $why"; last=$now
    fi
    sleep "$POLL"
done
[ "$(date +%s)" -gt "$t_wait" ] && [ $last != 0 ] && say "starting after $(( $(date +%s) - t_wait )) s of waiting"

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
setsid "${cmd[@]}" 8>&- 9>&- &
BPID=$!
say "running in $([ $SCOPE = 1 ] && echo "scope $UNIT.scope (MemoryHigh $MEM_HIGH, MemoryMax $MEM_MAX)" || echo "process group $BPID") target ${TARGET:-<checkout>/target}"
clear_at=0; frozen_at=0; last=0
while alive_pid "$BPID"; do
    why=$(reason)
    now=$(date +%s)
    if [ -n "$why" ]; then
        clear_at=0
        if [ "$STATE" = running ]; then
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
exit $rc
