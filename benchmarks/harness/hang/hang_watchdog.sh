#!/bin/bash
# hang_watchdog.sh <out-dir> <label>: hang watchdog beside a benchmark boot (generalises r3-kernels-20261206/watchdog.sh).
# Polls the engine every POLL s (30). It fires on the first of two events, once (one capture, then it ends):
#   - the engine's own verdict: GET /health answers 503 {"status":"down","reason":...} (a step hang after WW_STEP_HANG_S,
#     default 300 s, or any other fault; API.md "Health"),
#   - its own silence rule: /metrics shows requests active and processed_tokens unmoved for STILL polls (10 = 5 min).
# Boots that run this watchdog set WW_FAULT_EXIT_SECONDS=0 (warm_bracket.sh SESSION_ENV, confidence_trace_boot.sh,
# clear_mode3_hang.sh): the engine then reports down and refuses admissions but never exits on its own, so its fault
# exit (about 95 s after a step hang) cannot cut the capture short; the capture's `docker stop` ends it (code review API
# pass 4, P1). On firing it:
#   1. records HANG-<label> with the event (arm.sh's faulted() and warm_bracket.py --hang-file read it),
#   2. dumps symbolised host stacks: hang_stacks.sh stacks -> <label>.hang-<ts>.{stacks.1,stacks.2,threads,maps,summary},
#   3. if the boot armed a user-triggered GPU core (CUDA_ENABLE_USER_TRIGGERED_COREDUMP=1,
#      CUDA_COREDUMP_PIPE=/prefix/corepipe.cuda.%h.%p; not possible on nsys boots, CUPTI disables cores), writes to the pipe
#      and waits up to CORE_WAIT s (180) for the core to stop growing,
#   4. runs cuda-gdb (target cudacore) on every core.* in <out-dir>/prefix-scratch against the container's binary,
#   5. saves the server log and stops the container.
# It ends on its own once the container SVC is gone (a driver's teardown, a hold that died), and it keeps none of the
# driver's descriptors (tools/ww_env.sh ww_close_inherited_fds, first thing): an orphaned watchdog never holds the GPU
# job lock the driver took (ops review pass 7, V3). Drivers also kill it on every exit path (lib.sh HARNESS_BG_PIDS,
# warm_bracket.sh WD).
# Env: SVC (white-whale-bench, the harness container), METRICS_URL (http://127.0.0.1:${WW_PORT:-8001}/metrics),
#      HEALTH_URL (METRICS_URL with /health for /metrics; no key), API_KEY or WW_ENV_FILE
#      (tools/ww_env.sh ww_api_key: the file deploy/.env names in its WW_ENV_FILE line, then deploy/.env; the key goes
#      to a private header file for curl, tools/ww_env.sh auth_header_file, never on a command line),
#      POLL, STILL, CORE_WAIT, plus hang_stacks.sh's SAMPLES / GAP / WW_GDB_IMAGE.
O=$1; label=$2
[ -d "$O" ] && [ -n "$label" ] || { echo "usage: hang_watchdog.sh <out-dir> <label>" >&2; exit 64; }
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../../../tools/ww_env.sh
source "$HERE/../../../tools/ww_env.sh"; ww_env_import  # legacy-prefix exports -> WW_*
ww_close_inherited_fds   # the driver's descriptors (the GPU job lock among them) stay with the driver (pass 7, V3)
SVC=${SVC:-white-whale-bench}; URL=${METRICS_URL:-http://127.0.0.1:${WW_PORT:-8001}/metrics}
HEALTH_URL=${HEALTH_URL:-${URL%/metrics}/health}
POLL=${POLL:-30}; STILL=${STILL:-10}; CORE_WAIT=${CORE_WAIT:-180}
API_KEY=$(ww_api_key)  # as lib.sh load_key: first non-empty WW_API_KEY / LITELLM_MASTER_KEY, env then env files
trap auth_cleanup EXIT; trap 'exit 143' INT TERM HUP  # the driver ends the watchdog with kill
auth_header_file || exit 1
log() { echo "$(date -Is) $*" >> "$O/HANG-$label"; }

user_core() { # trigger a GPU core through the driver's pipe, if the boot created one; wait for the file to settle
    local pipe before n s0 s1 i
    pipe=$(ls "$O"/prefix-scratch/corepipe.cuda.* 2>/dev/null | head -1)
    [ -p "$pipe" ] || { log "no corepipe in prefix-scratch (user-triggered GPU core not armed)"; return 0; }
    before=$(ls "$O"/prefix-scratch/core.* 2>/dev/null | wc -l)
    timeout 10 sh -c "echo 1 > '$pipe'" && log "wrote $pipe" || { log "write to $pipe failed or blocked"; return 0; }
    for i in $(seq 1 "$CORE_WAIT"); do
        n=$(ls "$O"/prefix-scratch/core.* 2>/dev/null | wc -l)
        if [ "$n" -gt "$before" ]; then
            s0=$(du -sb "$O"/prefix-scratch/core.* | awk '{s+=$1} END {print s}'); sleep 3
            s1=$(du -sb "$O"/prefix-scratch/core.* | awk '{s+=$1} END {print s}')
            [ "$s0" = "$s1" ] && { log "user-triggered GPU core written ($s1 bytes) after ${i}s"; return 0; }
        fi
        sleep 1
    done
    log "no GPU core after ${CORE_WAIT}s"
}

# engine_down: the reason when GET /health answers 503 with status "down"; nothing while the engine serves, starts or
# does not answer (the silence rule still covers an engine that stops answering).
engine_down() {
    local out
    out=$(curl -s -m 10 -w '\n%{http_code}' "$HEALTH_URL") || return 0
    [ "${out##*$'\n'}" = 503 ] || return 0
    printf '%s' "${out%$'\n'*}" | python3 -c 'import json, sys
try:
    h = json.load(sys.stdin)
except ValueError:
    sys.exit(0)
if isinstance(h, dict) and h.get("status") == "down":
    print(" ".join(str(h.get("reason") or "unknown reason").split()))' 2>/dev/null
}

# capture EVENT: the forensics, once per watchdog run (the caller ends the loop after it).
capture() {
    local ts P
    ts=$(date +%s); P="$O/$label.hang-$ts"
    log "$1"
    env -u SHELLOPTS bash "$HERE/hang_stacks.sh" stacks "$SVC" "$P" >> "$O/HANG-$label" 2>&1
    user_core
    env -u SHELLOPTS bash "$HERE/hang_stacks.sh" cores "$O/prefix-scratch" "$SVC" "$P" >> "$O/HANG-$label" 2>&1
    docker logs -t "$SVC" > "$O/$label.hang.server.log" 2>&1
    docker stop -t 30 "$SVC" >/dev/null; log "stopped $SVC"
}

last=-1; still=0
while sleep "$POLL"; do
    # the container is gone (teardown, a dead hold): nothing left to watch; no HANG-<label> line, this is no hang
    docker ps -q -f "name=^$SVC\$" 2>/dev/null | grep -q . || { echo "hang_watchdog: $SVC is gone; ending" >&2; exit 0; }
    reason=$(engine_down)
    if [ -n "$reason" ]; then capture "engine down: $reason (GET /health 503)"; break; fi
    m=$(ww_curl -s -m 10 "$URL") || continue
    read -r tok active < <(echo "$m" | python3 -c 'import json,sys; m=json.load(sys.stdin); print(m["processed_tokens"], m["active"])' 2>/dev/null) || continue
    if [ "${active:-0}" -gt 0 ] && [ "$tok" = "$last" ]; then still=$((still+1)); else still=0; fi
    last=$tok
    if [ $still -ge "$STILL" ]; then capture "stall: processed_tokens=$tok active=$active for $((POLL*STILL)) s"; break; fi
done
