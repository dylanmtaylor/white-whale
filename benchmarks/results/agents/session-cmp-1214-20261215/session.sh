#!/bin/bash
# Session cmp-1214 driver (from session pack-1214-inv's session.sh). Holds the GPU job lock (fd 9) for its whole life,
# so every GPU test run and harness driver it starts inherits it (WW_GPU_LOCK_FD). Stages are popped one at a time from
# $S/queue (first line), so stages can be appended while it runs:
#   SH:<script> [args]  run $S/<script> (env -u SHELLOPTS bash), output $S/<script-stem>[-args].out
#   IDLE                wait (up to 30 min) until production has no request in flight and none in the last 90 s
#   DOWN                stop production (model-cli stop)
#   UP                  restore production when it is down (model-cli switch white-whale)
#   END                 exit (the EXIT trap restores production)
# Production on this host is started by the model-rotation tool (~/llm/models/white-whale.yml); the restore uses the
# same tool, with every WW_* name stripped from its environment (lib.sh production_env's rule).
cd /tmp/ww-cmp || exit 2
S=$PWD/benchmarks/results/agents/session-cmp-1214-20261215
X0=$(cat "$S/X0")
exec 9>>"${WW_GPU_LOCK:-/tmp/ds4-gpu-job.lock}"
flock -n 9 || { echo "$(date -Is) GPU job lock busy" >> "$S/run.log"; exit 75; }
export WW_GPU_LOCK_FD=9 WW_SESSION_DIR=$S
log() { echo "$(date -Is) $*" >> "$S/run.log"; }
xid() { journalctl -k -b 2>/dev/null | grep -ci xid || true; }
prod_up() { docker ps --format '{{.Names}}' | grep -qx white-whale; }
mcli() {
    local unset=(-u SHELLOPTS) n
    for n in $(compgen -e); do case $n in WW_*|DS4_*) unset+=(-u "$n") ;; esac; done
    env "${unset[@]}" MODEL_CLI_NO_UPDATE=1 model-cli "$@" < /dev/null
}
health() { curl -s -o /dev/null -w '%{http_code}' -m 5 http://127.0.0.1:8001/health; }
restore() {
    if ! prod_up; then
        docker ps -q -f name='^white-whale-bench$' | grep -q . && { log "bench container still up: stop"; docker stop -t 240 white-whale-bench >> "$S/run.log" 2>&1; docker rm white-whale-bench >> "$S/run.log" 2>&1; }
        log "production not up: model-cli switch white-whale"
        mcli switch white-whale >> "$S/restore.out" 2>&1; log "model-cli switch rc=$?"
    fi
    local h=000
    for _ in $(seq 1 60); do h=$(health); [ "$h" = 200 ] && break; sleep 5; done
    log "production health $h; $(docker ps --format '{{.Names}} {{.Image}} {{.Status}}' | grep '^white-whale ')"
}
stop_prod() {
    prod_up || { log "production already down"; return 0; }
    log "model-cli stop"; mcli stop >> "$S/restore.out" 2>&1; log "model-cli stop rc=$?"
    prod_up && { log "production still up after stop"; return 1; }
    return 0
}
final() {
    restore
    log "end: Xid $(xid); /home free $(df -h --output=avail /home | tail -1)"
}
trap final EXIT
log "session start (pid $$); Xid $(xid) (X0 $X0); /home free $(df -h --output=avail /home | tail -1)"
IDLE_MAX=${IDLE_MAX:-10800}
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
        IDLE) for _ in $(seq 1 60); do python3 -I "$S/idle_check.py" >> "$S/idle.log" 2>&1 && break; sleep 30; done
              python3 -I "$S/idle_check.py" >> "$S/idle.log" 2>&1 && log "production idle" || log "production still busy after 30 min: going ahead" ;;
        DOWN) stop_prod || { : > "$S/queue"; touch "$S/ATTENTION"; } ;;
        UP) restore ;;
        END) break ;;
        *) log "unknown stage $st" ;;
    esac
done
log "session loop done"
