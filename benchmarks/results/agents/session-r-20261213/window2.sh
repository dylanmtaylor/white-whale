#!/bin/bash
# Session R second production window (after the roll): PDL racecheck (<= 45 min, killed if MemAvailable < 40 GiB:
# a full-model racecheck needs ~180-200 GB RSS, ledger), then the bracket's missing mixed prefill + decode pair on a
# held white-whale:pdl-e89de80 boot (PRIME=none, production settings + pins; C then P = WW_PDL=1, fresh seeds), then
# production restored (tools/ww up on latest = 32cd104).
cd /home/theo/llm/white-whale || exit 2
S=$PWD/benchmarks/results/agents/session-r-20261213
log() { echo "$(date -Is) $*" >> "$S/window2.log"; }
xid() { journalctl -k -b 2>/dev/null | grep -ci xid; }
trap 'docker ps --format "{{.Names}}" | grep -qx white-whale || { log "trap: restore"; python3 tools/ww up >> "$S/window2.log" 2>&1; }' EXIT
for _ in $(seq 1 60); do python3 -I "$S/idle_check.py" >> "$S/window2.idle.log" 2>&1 && break; sleep 30; done
python3 -I "$S/idle_check.py" > /dev/null 2>&1 || { log "production busy for 30 min"; exit 3; }
x0=$(xid); log "production down (Xid $x0)"
python3 tools/ww down >> "$S/window2.log" 2>&1
env -u SHELLOPTS bash "$S/pdl_race.sh" >> "$S/window2.log" 2>&1 &
rp=$!; minavail=999
while kill -0 $rp 2>/dev/null; do
    a=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo); [ "$a" -lt "$minavail" ] && minavail=$a
    if [ "$a" -lt 40 ]; then
        log "MemAvailable $a GiB < 40: stopping the racecheck"
        for p in $(ps -eo pid,comm | awk '$2 ~ /compute-sanit|white_whale/ {print $1}'); do kill "$p"; done
    fi
    sleep 5
done
wait $rp; log "racecheck finished; min MemAvailable $minavail GiB; Xid $(xid)"
[ "$(xid)" = "$x0" ] || { log "new Xid: stop"; exit 5; }
for _ in $(seq 1 60); do nvidia-smi -i 1,2 --query-compute-apps=pid --format=csv,noheader | grep -q . || break; sleep 5; done
D=$S/PM; mkdir -p "$D/runs"
WW_IMAGE=white-whale:pdl-e89de80 STOP_PRODUCTION=1 HOLD=1 PRIME=none NO_RESTORE=1 RESTORE_IF_EXPIRED=1 HOLD_MAX_S=3600 \
    WW_BENCH_OUT=$D setsid nohup env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh > "$S/PM.out" 2>&1 < /dev/null &
for _ in $(seq 1 60); do [ -e "$D/HOLDING" ] && break; [ -e "$D/DONE" ] && break; sleep 5; done
[ -e "$D/HOLDING" ] || { log "PM boot did not hold"; exit 4; }
KEY=$(cd tools && python3 -c 'import ww_env; print(ww_env.api_key() or "")'); export API_KEY="$KEY"
B=http://127.0.0.1:8001
for a in C:7101 P:7102; do
    arm=${a%%:*}; sd=${a#*:}; spec=C; [ $arm = P ] && spec='P:WW_PDL=1'
    python3 -I benchmarks/harness/warm_bracket.py flip --base $B "$spec" > "$D/runs/flip-$arm.json" 2>&1
    curl -s -m 20 -H "Authorization: Bearer $KEY" $B/metrics > "$D/runs/metrics-mixed-$arm-before.json"
    timeout 580 python3 -I tools/mixed_prefill_decode.py --base $B --waves 3 --seed $sd > "$D/runs/mixed-$arm.out" 2> "$D/runs/mixed-$arm.err"
    log "mixed-$arm rc=$? $(tail -2 "$D/runs/mixed-$arm.out" | tr '\n' ' ')"
    curl -s -m 20 -H "Authorization: Bearer $KEY" $B/metrics > "$D/runs/metrics-mixed-$arm-after.json"
done
docker logs white-whale-bench 2>&1 | grep -n -i -E 'panic|fatal|illegal|CUDA error|terminating worker|Warp MMU' | head -20 > "$D/runs/fatal-grep.txt"
touch "$D/RELEASE"; for _ in $(seq 1 60); do [ -e "$D/DONE" ] && break; sleep 5; done
rm -rf "$D/prefix-scratch"
log "PM released; Xid $(xid); fatal lines $(wc -l < "$D/runs/fatal-grep.txt")"
for _ in $(seq 1 60); do flock -n /tmp/ds4-gpu-job.lock true && break; sleep 5; done
python3 tools/ww up >> "$S/window2.log" 2>&1; log "ww up rc=$?; $(docker ps --format '{{.Names}} {{.Image}} {{.Status}}' | grep '^white-whale ')"
