#!/bin/bash
# Session pack-1214 driver (from session AD's session.sh). Holds the GPU job lock (fd 9) for its whole life, so every
# harness driver, GPU test and tools/ww call it starts inherits it (WW_GPU_LOCK_FD). Stages are popped one at a time
# from $S/queue (first line), so stages can be appended while it runs:
#   SH:<script> [args]  run $S/<script> (env -u SHELLOPTS bash), output $S/<script-stem>.out
#   UP                  restore production (tools/ww up of this worktree) when it is down and the pin is set
#   END                 exit (the EXIT trap restores production when the pin is set)
cd /tmp/ww-1214 || exit 2
S=$PWD/benchmarks/results/agents/session-pack-1214-20261214
X0=$(cat "$S/X0")
exec 9>>"${WW_GPU_LOCK:-/tmp/ds4-gpu-job.lock}"
flock -n 9 || { echo "$(date -Is) GPU job lock busy" >> "$S/run.log"; exit 75; }
export WW_GPU_LOCK_FD=9 WW_PROD_REPO=/tmp/ww-1214 WW_SESSION_DIR=$S
log() { echo "$(date -Is) $*" >> "$S/run.log"; }
xid() { journalctl -k -b 2>/dev/null | grep -ci xid || true; }
prod_up() { docker ps --format '{{.Names}}' | grep -qx white-whale; }
restore() {
    [ -e "$S/PINNED" ] || { log "restore skipped: no 1214 pin yet"; return 0; }
    if ! prod_up; then
        docker ps -q -f name='^white-whale-bench$' | grep -q . && { log "bench container still up: stop"; docker stop -t 120 white-whale-bench >> "$S/run.log" 2>&1; docker rm white-whale-bench >> "$S/run.log" 2>&1; }
        log "production not up: tools/ww up"; env -u WW_TP2_IMAGE -u WW_HOST_PREFIX_DIR python3 tools/ww up >> "$S/run.log" 2>&1; log "ww up rc=$?"
    fi
}
final() {
    restore
    log "end: Xid $(xid); /home free $(df -h --output=avail /home | tail -1); production: $(docker ps --format '{{.Names}} {{.Image}} {{.Status}}' | grep '^white-whale ')"
}
trap final EXIT
log "session start (pid $$); Xid $(xid) (X0 $X0); /home free $(df -h --output=avail /home | tail -1)"
IDLE_MAX=${IDLE_MAX:-28800}
idle=0
while :; do
    st=$(head -1 "$S/queue" 2>/dev/null)
    if [ -z "$st" ]; then
        [ $idle = 0 ] && log "queue empty: waiting (up to ${IDLE_MAX}s)"
        sleep 10; idle=$((idle + 10))
        [ $idle -ge "$IDLE_MAX" ] && { log "idle timeout"; break; }
        continue
    fi
    idle=0
    sed -i 1d "$S/queue"
    log "stage $st"
    x=$(xid); [ "$x" = "$X0" ] || { log "Xid changed ($X0 -> $x) before $st: stop"; touch "$S/ATTENTION"; break; }
    case $st in
        SH:*) a=${st#SH:}; f=${a%% *}; args=; [ "$a" != "$f" ] && args=${a#* }
              # shellcheck disable=SC2086
              env -u SHELLOPTS bash "$S/$f" $args > "$S/${f%.sh}${args:+-${args// /_}}.out" 2>&1; rc=$?
              log "$st rc=$rc"
              x=$(xid); [ "$x" = "$X0" ] || { log "Xid changed ($X0 -> $x) after $st: stop"; touch "$S/ATTENTION"; break; }
              [ $rc = 0 ] || { [ -s "$S/queue" ] && cat "$S/queue" >> "$S/queue.held"; : > "$S/queue"; touch "$S/ATTENTION"; log "ATTENTION: $st rc=$rc (queue moved to queue.held)"; } ;;
        UP) restore ;;
        END) break ;;
        *) log "unknown stage $st" ;;
    esac
done
log "session loop done"
