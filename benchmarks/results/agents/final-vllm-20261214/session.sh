#!/bin/bash
# session.sh <label:engine>...  session V (2026-12-14, final-vllm-20261214; from final-vllm-20261213/session.sh, adapted
# to the harness rules merged since): takes the GPU job lock (exec 9>>, held for the whole session: one GPU job),
# waits for an idle production (no foreign request in flight or in the last 90 s), records production (before), writes
# native-flags.env (production's own WW_* flags: no key, no setup names, no build revision), runs final.sh per spec in
# order (interleaved N1 V1 N2 V2 N3 V3), stops on a fault (Xid change, fatal log line, hang, dead container) or when
# /home falls below 80 GiB free, then takes every engine it started down and applies the harness restore rule
# (lib.sh restore_at_exit: an orphaned white-whale-bench goes down first, then tools/ww up without any harness setting;
# fallback model-cli switch white-whale) and records production (after). A signal ends it through the same trap.
REPO=/home/theo/llm/white-whale
O=$REPO/benchmarks/results/agents/final-vllm-20261214
export WW_BENCH_OUT=$O WW_SESSION_DIR=$O
source $REPO/benchmarks/harness/lib.sh
log() { echo "$(date -Is) $*" >> $O/runner.log; }
free_g() { df --output=avail -BG /home | tail -1 | tr -d ' G'; }
vllm_down() {
    docker ps -aq -f name='^dsv41-flash-exl3$' | grep -q . || return 0
    log "vLLM container dsv41-flash-exl3 still present: stopping and removing it"
    docker stop -t 240 dsv41-flash-exl3 >/dev/null 2>&1; docker rm dsv41-flash-exl3 >/dev/null 2>&1
}
record() { # record before|after: production container, mounts, env (no key), tools/ww status, /health
    {
        docker inspect white-whale --format '{{.Config.Image}} {{.Image}} {{json .Config.Cmd}} {{.HostConfig.NetworkMode}} {{.HostConfig.Runtime}} {{.State.Health.Status}}'
        docker inspect white-whale --format '{{range .Mounts}}{{.Source}} -> {{.Destination}}{{"\n"}}{{end}}'
        echo "--- tools/ww status"
        production_env "$REPO/tools/ww" status 2>&1 | sed -E 's/sk-[A-Za-z0-9]{8,}/$API_KEY/g'
        echo "health=$(curl -s -o /dev/null -m 10 -w '%{http_code}' http://127.0.0.1:8001/health)"
    } > "$O/production-$1.txt" 2>&1
    docker exec white-whale env 2>/dev/null | grep -E '^(WW_|CUDA_|RAYON|NVIDIA_VISIBLE)' | grep -vi key | LC_ALL=C sort > "$O/production-$1.env"
}
rm -f $O/SESSION-DONE $O/SESSION-STOPPED
# GPU job lock: opened with >> (never >), held until this script exits; every final.sh / driver inherits fd 9
exec 9>>"$GPU_LOCK"
flock -w 3600 -x 9 || { log "GPU lock busy for 1 h: not started"; touch $O/SESSION-STOPPED; exit 3; }
export WW_GPU_LOCK_FD=9
printf 'pid=%s comm=%s since=%s\n' "$$" "$(cat /proc/$$/comm)" "$(date -Is)" > "$GPU_LOCK"
for _ in $(seq 1 60); do python3 -I $O/idle_check.py >> $O/idle.log 2>&1 && break; sleep 30; done
python3 -I $O/idle_check.py >> $O/idle.log 2>&1 || { log "production busy for 30 min: not started"; touch $O/SESSION-STOPPED; exit 3; }
record before
# native-flags.env: production's flags as boot arguments (setup names stay with the harness: paths, GPUs, port, image)
grep -E '^WW_' $O/production-before.env | grep -vE '^WW_BUILD_REVISION=' | while IFS= read -r kv; do
    n=${kv%%=*}; [[ " ${SETUP_VARS[*]} " == *" $n "* ]] || printf '%s\n' "$kv"
done > $O/native-flags.env
install_restore_trap                                   # signal / error: engines down, restore rule, production: up|DOWN
harness_at_exit 'vllm_down; log "exit trap: restore rule follows"'
log "session start: $*; xid=$(xid_count) home_free=$(free_g)G harness=$(git -C $REPO rev-parse --short HEAD) production=$(head -1 $O/production-before.txt | cut -d' ' -f1-2) native_flags=$(wc -l < $O/native-flags.env)"
stop_production
for spec in "$@"; do
    IFS=: read -r label engine <<< "$spec"
    [ "$(free_g)" -ge 80 ] || { log "stop before $label: /home free $(free_g)G < 80G"; touch $O/SESSION-STOPPED; break; }
    for _ in $(seq 1 30); do apps=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader -i 1,2); [ -z "$apps" ] && break; sleep 2; done
    log "begin $label $engine; gpu1/2 apps: [${apps}] home_free=$(free_g)G"
    env -u SHELLOPTS bash $O/final.sh "$label" "$engine"
    rc=$(cat $O/DONE-$label 2>/dev/null)
    log "end $label rc=$rc fault=$([ -e $O/FAULT-$label ] && echo 1 || echo 0) $(grep -E 'prime_wall_s|client_failures|xid_after|env_unexpected_diff' $O/$label.meta | tr '\n' ' ') home_free=$(free_g)G"
    [ -e $O/FAULT-$label ] && { log "stop after $label (fault)"; touch $O/SESSION-STOPPED; break; }
done
log "arms finished: engines down, restoring production"
server_down; vllm_down
restore_at_exit
production_running || { log "tools/ww up did not start production: model-cli switch white-whale"; production_env model-cli switch white-whale >> $O/runner.log 2>&1; }
for _ in $(seq 1 60); do [ "$(curl -s -o /dev/null -m 5 -w '%{http_code}' http://127.0.0.1:8001/health)" = 200 ] && break; sleep 5; done
record after
log "session done; $(docker ps --format '{{.Names}} {{.Image}} {{.Status}}' | grep '^white-whale ') health=$(grep -o 'health=[0-9]*' $O/production-after.txt) xid=$(xid_count) home_free=$(free_g)G"
touch $O/SESSION-DONE
