#!/bin/bash
# Session decode-matrix driver (2026-12-16; from session cmp-1214's session.sh, without the queue). Holds the GPU job
# lock (fd 9) for its whole life, so every harness driver it starts inherits it (WW_GPU_LOCK_FD). Sequence:
#   host settings + Xid recorded; wait for production to be idle (idle_check.py, up to 30 min); stop production with
#   the rotation tool; runs $RUNS (default "N1 V1 N2 V2") with matrix.sh, each a fresh boot; before every run the host
#   settings, the Xid count and /home free space are checked: a change, a fault (FAULT-<run>) or a failed run stops
#   the session; at the end (EXIT trap) production is restored with the rotation tool and the host settings recorded.
# Production on this host is started by the model-rotation tool (~/llm/models/white-whale.yml); the restore uses the
# same tool, with every WW_* name stripped from its environment (lib.sh production_env's rule).
cd /tmp/ww-dm || exit 2
S=$PWD/benchmarks/results/agents/session-decode-matrix-20261216
O=$S/runs
exec 9>>"${WW_GPU_LOCK:-/tmp/ds4-gpu-job.lock}"
flock -n 9 || { echo "$(date -Is) GPU job lock busy" >> "$S/run.log"; exit 75; }
export WW_GPU_LOCK_FD=9 WW_SESSION_DIR=$O
log() { echo "$(date -Is) $*" >> "$S/run.log"; }
xid() { journalctl -k -b 2>/dev/null | grep -ci xid || true; }
prod_up() { docker ps --format '{{.Names}}' | grep -qx white-whale; }
free_g() { df --output=avail -BG /home | tail -1 | tr -d ' G'; }
mcli() {
    local unset=(-u SHELLOPTS) n
    for n in $(compgen -e); do case $n in WW_*|DS4_*) unset+=(-u "$n") ;; esac; done
    env "${unset[@]}" MODEL_CLI_NO_UPDATE=1 model-cli "$@" < /dev/null
}
health() { curl -s -o /dev/null -w '%{http_code}' -m 5 http://127.0.0.1:8001/health; }
settings() { env -u SHELLOPTS bash "$S/host_settings.sh" | grep -v '^#'; }
restore() {
    local c
    for c in white-whale-bench dsv41-flash-exl3; do
        docker ps -aq -f name="^$c\$" | grep -q . && { log "$c still present: stop + rm"; docker stop -t 240 "$c" >> "$S/run.log" 2>&1; docker rm "$c" >> "$S/run.log" 2>&1; }
    done
    if ! prod_up; then
        log "production not up: model-cli switch white-whale"
        mcli switch white-whale >> "$S/restore.out" 2>&1; log "model-cli switch rc=$?"
    fi
    local h=000
    for _ in $(seq 1 60); do h=$(health); [ "$h" = 200 ] && break; sleep 5; done
    log "production health $h; $(docker ps --format '{{.Names}} {{.Image}} {{.Status}}' | grep '^white-whale ')"
}
final() {
    restore
    settings > "$S/host-settings-end.txt"
    log "end: Xid $(xid) (X0 $X0); /home free $(free_g)G; host settings $(cmp -s "$S/host-settings-start.txt" "$S/host-settings-end.txt" && echo unchanged || echo CHANGED)"
}
X0=$(xid); echo "$X0" > "$S/X0"
settings > "$S/host-settings-start.txt"
trap final EXIT
log "session start (pid $$); Xid $X0; /home free $(free_g)G; image $(docker image inspect white-whale:latest --format '{{.Id}}' | cut -c1-19)"
for _ in $(seq 1 60); do python3 -I "$S/idle_check.py" >> "$S/idle.log" 2>&1 && break; sleep 30; done
python3 -I "$S/idle_check.py" >> "$S/idle.log" 2>&1 && log "production idle" || log "production still busy after 30 min: going ahead"
if prod_up; then log "model-cli stop"; mcli stop >> "$S/restore.out" 2>&1; log "model-cli stop rc=$?"; fi
prod_up && { log "production still up after stop: abort"; exit 3; }
echo "$(date -Is) session.sh $$: stopped white-whale (model-cli stop)" >> "$O/production-stopped"
for run in ${RUNS:-N1 V1 N2 V2}; do
    x=$(xid); [ "$x" = "$X0" ] || { log "Xid changed ($X0 -> $x) before $run: stop"; touch "$S/ATTENTION"; break; }
    settings > "$S/host-settings-before-$run.txt"
    cmp -s "$S/host-settings-start.txt" "$S/host-settings-before-$run.txt" || { log "host settings changed before $run: stop"; touch "$S/ATTENTION"; break; }
    [ "$(free_g)" -ge 80 ] || { log "/home free $(free_g)G < 80G before $run: stop"; touch "$S/ATTENTION"; break; }
    case $run in N*) engine=native ;; V*) engine=vllm ;; *) log "unknown run $run"; continue ;; esac
    log "run $run ($engine) begin; /home free $(free_g)G"
    WW_IMAGE=white-whale:latest env -u SHELLOPTS bash "$S/matrix.sh" "$run" "$engine" > "$S/matrix-$run.out" 2>&1; rc=$?
    log "run $run end rc=$rc fault=$([ -e "$O/FAULT-$run" ] && echo 1 || echo 0) $(grep -E 'client_failures|xid_after|env_unexpected_diff|engram_resident|_incomplete|ctx_.*_rc' "$O/$run.meta" | tr '\n' ' ') home_free=$(free_g)G"
    [ -e "$O/FAULT-$run" ] && { log "FAULT in $run: stop"; touch "$S/ATTENTION"; break; }
    [ $rc = 0 ] || { log "run $run rc=$rc: stop"; touch "$S/ATTENTION"; break; }
done
log "session loop done"
