# shellcheck shell=bash
# White Whale environment flags for the bash drivers: `WW_*` names, legacy `DS4_*` as an alias.
# The one place in the shell tooling that knows about the alias (src/env.rs, native/env_flag.cuh and
# tools/ww_env.py are the other three; docs/notes/rename-white-whale-2026-12-09.md, "Stage 1b"). Source it.
#
#   ww_env_import      every exported DS4_X: export it as WW_X when WW_X is unset, then un-export DS4_X
#                      (children see only WW_*; the calling script keeps its own variable). Logs `env: DS4_X is deprecated, use WW_X` once per
#                      variable; when both are set and differ, WW_X wins and a warning is logged.
#   ww_env_kv K=V      print the assignment with a legacy key renamed (and the same one-line report).
#   ww_api_key         print the engine's bearer token (same order as tools/ww_env.py api_key): API_KEY, then
#                      the first non-empty WW_API_KEY / LITELLM_MASTER_KEY / DSV41_API_KEY from the environment,
#                      then from each file of ww_env_files in turn; status 1 when none.
#   ww_env_files       print the env files in lookup order (tools/ww_env.py env_files): $WW_ENV_FILE alone when the
#                      environment sets it; else the file deploy/.env names in its WW_ENV_FILE line, then deploy/.env.
#                      Compose takes them reversed (later --env-file wins), so the bridged file wins there too.
#   auth_header_file   write "Authorization: Bearer <key>" and "x-api-key: <key>" (the Anthropic wire) for $API_KEY
#                      to a private file (mode 0600, in a mktemp -d directory under $XDG_RUNTIME_DIR, else $TMPDIR
#                      or /tmp; never under a run's output directory, whose files get committed) and export
#                      AUTH_HDR=<path>. One file per process: a second call in the same shell rewrites it; a nested
#                      driver writes its own, so a caller that exits first never pulls it away. Open server (empty
#                      API_KEY): no file, AUTH_HDR="".
#   ww_curl ARGS...    curl -H @"$AUTH_HDR" ARGS... (curl >= 7.55 reads headers from a file); plain curl when
#                      AUTH_HDR is empty. Exported, so `bash -c` commands can call it too.
#   auth_cleanup       remove the file this shell's auth_header_file created (call it in the EXIT trap); an
#                      inherited file (the caller's) is left alone.
#   ww_gpu_lock FILE [WAIT_S]  take the GPU job lock, reentrant within a session (section "GPU job lock" below).
# The key never goes on a command line: every process's argv is readable by every user (ps, /proc/<pid>/cmdline).
_WW_ENV_REPORTED=${_WW_ENV_REPORTED:-}

_ww_env_report() { # _ww_env_report LEGACY WW differ(0|1)
    case " $_WW_ENV_REPORTED " in *" $2 "*) return 0 ;; esac
    _WW_ENV_REPORTED="$_WW_ENV_REPORTED $2"
    if [ "$3" = 1 ]; then
        echo "env: warning: $2 and $1 are both set and differ; using $2 ($1 is deprecated)" >&2
    else
        echo "env: $1 is deprecated, use $2" >&2
    fi
}

ww_env_import() {
    local name ww
    for name in $(compgen -e); do
        case $name in DS4_?*) ;; *) continue ;; esac
        ww="WW_${name#DS4_}"
        if [ -z "${!ww+x}" ]; then
            export "$ww=${!name}"
            _ww_env_report "$name" "$ww" 0
        elif [ "${!ww}" != "${!name}" ]; then
            _ww_env_report "$name" "$ww" 1
        else
            _ww_env_report "$name" "$ww" 0
        fi
        export "$ww"  # a set-but-unexported WW_X must still reach the children
        export -n "$name"
    done
}

ww_env_kv() {
    local kv=$1 key=${1%%=*}
    case $key in
    DS4_?*)
        local ww="WW_${key#DS4_}"
        _ww_env_report "$key" "$ww" 0
        printf '%s\n' "$ww=${kv#*=}"
        ;;
    *) printf '%s\n' "$kv" ;;
    esac
}

_WW_ENV_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# _ww_invoking_home: the home of the user who runs the tool; under sudo (SUDO_USER set, not root) that user's home from
# the password database, never root's (tools/ww_env.py invoking_home; ops review pass 2, N3)
_ww_invoking_home() {
    local h=""
    if [ -n "${SUDO_USER:-}" ] && [ "$SUDO_USER" != root ]; then
        h=$(getent passwd "$SUDO_USER" 2>/dev/null | cut -d: -f6)
    fi
    printf '%s\n' "${h:-$HOME}"
}
ww_env_files() {
    local named
    if [ -n "${WW_ENV_FILE:-}" ]; then printf '%s\n' "$WW_ENV_FILE"; return 0; fi
    if [ -f "$_WW_ENV_REPO/deploy/.env" ]; then
        named=$(grep -E '^WW_ENV_FILE=' "$_WW_ENV_REPO/deploy/.env" | head -1 | cut -d= -f2-) || named=""  # set -e callers
        # shellcheck disable=SC2088  # a literal ~/ in the file is expanded here, as tools/ww_env.py does
        case $named in
        "~/"*) named="$(_ww_invoking_home)/${named#"~/"}" ;;
        '$HOME/'*) named="$(_ww_invoking_home)/${named#'$HOME/'}" ;;
        '${HOME}/'*) named="$(_ww_invoking_home)/${named#'${HOME}/'}" ;;
        esac
        [ -z "$named" ] || printf '%s\n' "$named"
    fi
    printf '%s\n' "$_WW_ENV_REPO/deploy/.env"
}

ww_api_key() {
    local n f v files=()
    for n in API_KEY WW_API_KEY LITELLM_MASTER_KEY DSV41_API_KEY; do
        [ -n "${!n:-}" ] && { printf '%s\n' "${!n}"; return 0; }
    done
    while IFS= read -r f; do [ -f "$f" ] && files+=("$f"); done < <(ww_env_files)
    # name by name over every file (as Compose resolves ${WW_API_KEY:-${LITELLM_MASTER_KEY}} for the server)
    for n in WW_API_KEY LITELLM_MASTER_KEY DSV41_API_KEY; do
        for f in "${files[@]}"; do
            v=$(grep -E "^$n=" "$f" | head -1 | cut -d= -f2-)
            [ -n "$v" ] && { printf '%s\n' "$v"; return 0; }
        done
    done
    return 1
}

auth_header_file() {
    local d
    if [ -z "${API_KEY:-}" ]; then auth_cleanup; export AUTH_HDR=""; return 0; fi
    if [ "${AUTH_HDR_OWNER:-}" != "$$" ] || [ ! -d "${AUTH_HDR%/*}" ]; then
        d=$(umask 077 && mktemp -d "${XDG_RUNTIME_DIR:-${TMPDIR:-/tmp}}/ww-auth.XXXXXX") || return 1
        export AUTH_HDR="$d/headers" AUTH_HDR_OWNER=$$
    fi
    # printf is a builtin: the key reaches the file without any process argv
    (umask 077 && printf 'Authorization: Bearer %s\nx-api-key: %s\n' "$API_KEY" "$API_KEY" > "$AUTH_HDR") || return 1
}
ww_curl() {
    if [ -n "${AUTH_HDR:-}" ]; then curl -H @"$AUTH_HDR" "$@"; else curl "$@"; fi
}
export -f ww_curl
auth_cleanup() {
    [ -n "${AUTH_HDR:-}" ] && [ "${AUTH_HDR_OWNER:-}" = "$$" ] || return 0
    case ${AUTH_HDR%/*} in */ww-auth.*) rm -rf -- "${AUTH_HDR%/*}" ;; esac
    unset AUTH_HDR AUTH_HDR_OWNER
}

# ------------------------------------------------------------------------------------------------ GPU job lock
# One GPU job at a time (benchmarks/harness/README.md "GPU job lock"; ops review pass 6, U1 / U2; pass 7, V1 / V3). Every
# harness boot (benchmarks/harness/lib.sh gpu_lock_take: server_up, stop_production, warm_bracket.sh and the session
# drivers) and every GPU test target (tools/ww_build.sh WW_BUILD_TEST_LOCK, which tools/test_gpu.sh sets to WW_GPU_LOCK)
# holds the lock file WW_GPU_LOCK (default /tmp/ds4-gpu-job.lock). The lock is reentrant within a session: a session
# script takes it once and every driver and GPU test it runs proceeds.
#   1. Inherited descriptor: a descriptor of this process names FILE and holds the lock (WW_GPU_LOCK_FD first, then
#      any other: `flock FILE cmd`, a session's `exec 9>>FILE; flock 9`). Nothing to take.
#   2. Ancestor holder: the process the kernel's lock table names as holding FILE (/proc/locks; once that process is
#      gone, a live process with FILE open, which inherited its descriptor) is an ancestor of this process (a child
#      whose descriptors were closed, e.g. by Python's subprocess). Nothing to take. The owner line in FILE
#      (`pid=<pid> comm=<name> since=<time>`, written by step 3) is for people only: any `exec 9>FILE` empties it, so
#      no decision reads it (pass 7, V1).
#   3. Otherwise flock -n (-w WAIT_S when given) on a new descriptor; on success the owner line goes to FILE and
#      WW_GPU_LOCK_FD is exported, so children inherit the lock.
# ww_gpu_lock FILE [WAIT_S]: status 0 when held (WW_GPU_LOCK_HOW = inherited | ancestor | taken); 1 when another
# process holds it (WW_GPU_LOCK_WHY names the live holders by pid and command name, never their arguments); 2 when
# FILE cannot be opened. Call it in the shell that needs the lock, never in $(...): the descriptor would close with it.
# ww_gpu_lock_holders FILE: print the pids that hold FILE (step 2's rule), one per line; nothing when it is free.
# ww_close_inherited_fds: close every descriptor above 2 of this shell except the script it runs (bash keeps it open).
# A background helper of a lock holder calls it first (benchmarks/harness/lib.sh harness_bg for every background
# loop, hang/hang_watchdog.sh itself): it keeps none of its parent's descriptors, so it never holds the GPU job lock
# after the holder exits (pass 7, V3; pass 8, W3). tools/ww up takes the lock with ww_gpu_lock for its compose call.
WW_GPU_LOCK_DEFAULT=/tmp/ds4-gpu-job.lock
_ww_ppid() { awk '/^PPid:/ {print $2}' "/proc/$1/status" 2>/dev/null; }
_ww_is_ancestor() { # _ww_is_ancestor PID: PID is a proper ancestor of this shell (parent pids from /proc/<pid>/status)
    local o=$1 p n=0
    [ -n "$o" ] && [ "$o" != "$BASHPID" ] || return 1
    p=$(_ww_ppid "$BASHPID")
    while [ -n "$p" ] && [ "$p" -gt 1 ] && [ $n -lt 64 ]; do
        [ "$p" = "$o" ] && return 0
        p=$(_ww_ppid "$p"); n=$((n + 1))
    done
    return 1
}
_ww_comm() { cat "/proc/$1/comm" 2>/dev/null || echo '?'; }   # the command name only, never the arguments
# _ww_lock_acquirer INODE: the pid /proc/locks records for the FLOCK on INODE (the process that took it; the entry
# outlives that process while another process keeps the descriptor), or nothing when no lock is held
_ww_lock_acquirer() {
    awk -v i=":$1" '$2 == "FLOCK" && substr($6, length($6) - length(i) + 1) == i { print $5; exit }' /proc/locks 2>/dev/null
}
_ww_descends_from() { # _ww_descends_from PID ROOT: PID is ROOT or one of its descendants
    local p=$1 n=0
    while [ -n "$p" ] && [ "$p" -gt 1 ] && [ $n -lt 64 ]; do
        [ "$p" = "$2" ] && return 0
        p=$(_ww_ppid "$p"); n=$((n + 1))
    done
    return 1
}
ww_gpu_lock_holders() { # ww_gpu_lock_holders FILE [SELF]: SELF (default this shell) and its descendants are left out
    local f=${1:-} self=${2:-$BASHPID} want ino pid pat p
    [ -n "$f" ] || return 1
    want=$(readlink -m -- "$f")
    ino=$(stat -L -c %i -- "$want" 2>/dev/null) || return 1
    pid=$(_ww_lock_acquirer "$ino")
    [ -n "$pid" ] || return 0   # no FLOCK on the file: free
    if [ -d "/proc/$pid" ]; then printf '%s\n' "$pid"; return 0; fi
    # the acquirer is gone but the lock is held: the live processes with the file open share its descriptor (one
    # find over /proc, never a readlink per descriptor). The caller and its own children (the pipeline below,
    # a shell whose descriptor the caller opened) are not holders.
    pat=$(printf '%s' "$want" | sed 's/[][*?\\]/\\&/g')
    for p in $(find /proc/[0-9]*/fd -maxdepth 1 -lname "$pat" -printf '%h\n' 2>/dev/null \
            | sed 's#^/proc/##; s#/fd$##' | sort -un); do
        [ -d "/proc/$p" ] && ! _ww_descends_from "$p" "$self" && printf '%s\n' "$p"
    done
    return 0
}
ww_gpu_lock() {
    local f=${1:-} wait=${2:-0} me=$BASHPID want cand fd pid who="" cands=()
    WW_GPU_LOCK_HOW="" WW_GPU_LOCK_WHY=""
    [ -n "$f" ] || { WW_GPU_LOCK_WHY="no GPU job lock file named"; return 2; }
    want=$(readlink -m -- "$f")
    # 1. an inherited (or this shell's own) descriptor that holds it
    [ -n "${WW_GPU_LOCK_FD:-}" ] && cands+=("$WW_GPU_LOCK_FD")
    for cand in /proc/"$BASHPID"/fd/*; do cands+=("${cand##*/}"); done
    for cand in "${cands[@]}"; do
        [ "$cand" -gt 2 ] 2>/dev/null || continue
        [ "$(readlink -- "/proc/$BASHPID/fd/$cand" 2>/dev/null)" = "$want" ] || continue
        if flock -n -x "$cand" 2>/dev/null; then
            export WW_GPU_LOCK_FD=$cand; WW_GPU_LOCK_HOW=inherited; return 0
        fi
    done
    # 2. the kernel's holder is an ancestor
    for pid in $(ww_gpu_lock_holders "$want" "$me"); do
        if _ww_is_ancestor "$pid"; then WW_GPU_LOCK_HOW=ancestor; return 0; fi
    done
    # 3. take it
    exec {fd}>>"$f" || { WW_GPU_LOCK_WHY="cannot open the GPU job lock $f"; return 2; }
    if { [ "$wait" -gt 0 ] 2>/dev/null && flock -w "$wait" -x "$fd"; } || flock -n -x "$fd"; then
        printf 'pid=%s comm=%s since=%s\n' "$BASHPID" "$(_ww_comm "$BASHPID")" "$(date -Is)" > "$f"
        export WW_GPU_LOCK_FD=$fd; WW_GPU_LOCK_HOW=taken; return 0
    fi
    exec {fd}>&-
    # the holders, from the kernel's lock table (never the owner line: a sibling's `exec 9>FILE` may have emptied it)
    for pid in $(ww_gpu_lock_holders "$want" "$me"); do who="$who${who:+, }pid $pid ($(_ww_comm "$pid"))"; done
    if [ -n "$who" ]; then WW_GPU_LOCK_WHY="the GPU job lock $f is held by $who"
    else WW_GPU_LOCK_WHY="the GPU job lock $f is held by another process"; fi
    return 1
}
ww_close_inherited_fds() {
    local self cand fd
    self=$(readlink -f -- "${BASH_SOURCE[-1]}" 2>/dev/null)
    for cand in /proc/"$BASHPID"/fd/*; do
        fd=${cand##*/}
        [ "$fd" -gt 2 ] 2>/dev/null || continue
        [ "$(readlink -- "$cand" 2>/dev/null)" = "$self" ] && continue
        { exec {fd}>&-; } 2>/dev/null   # the braces keep the redirection off the shell itself
    done
    unset WW_GPU_LOCK_FD
}
