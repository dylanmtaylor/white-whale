#!/bin/bash
# Session T L2 + L3 chain: idle check, production down, L2 (identity + racecheck), then the held L3 bracket
# (RESTORE=always: the bracket's trap restores production). A failure or a new Xid restores production and stops.
cd /home/theo/llm/white-whale || exit 2
S=$PWD/benchmarks/results/agents/session-t-20261213
log() { echo "$(date -Is) $*" >> "$S/l23.log"; }
stop() { log "stop: $1"; python3 tools/ww up >> "$S/l23.log" 2>&1; touch "$S/FAULT"; exit 1; }
xid() { journalctl -k -b 2>/dev/null | grep -ci xid; }
for _ in $(seq 1 60); do python3 -I "$S/idle_check.py" >> "$S/l23.idle.log" 2>&1 && break; sleep 30; done
python3 -I "$S/idle_check.py" > /dev/null 2>&1 || { log "production busy for 30 min"; exit 3; }
x0=$(xid); log "production down (Xid $x0)"
python3 tools/ww down >> "$S/l23.log" 2>&1
env -u SHELLOPTS bash "$S/l2.sh" >> "$S/l23.log" 2>&1; rc=$?
log "l2 rc=$rc"
[ "$(xid)" = "$x0" ] || stop "Xid after L2"
[ $rc = 0 ] || stop "identity failed"
if [ "${L2_ONLY:-0}" = 1 ]; then python3 tools/ww up >> "$S/l23.log" 2>&1; log "L2 only: production restored"; exit 0; fi
for _ in $(seq 1 60); do flock -n /tmp/ds4-gpu-job.lock true && break; sleep 5; done
log "L3 bracket boot"
WW_IMAGE=white-whale:pdl-a9ff8c8 STOP_PRODUCTION=1 HOLD=1 PRIME=cold PHASES=c1,plan1 RESTORE=always BOOT_ENV="WW_PREFIX_TURN_STEPS=1" \
    RESTORE_IF_EXPIRED=1 HOLD_MAX_S=7200 WW_BENCH_OUT=$S/L3 \
    setsid nohup env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh C P1:WW_PDL=1 C PV:WW_PDL=1,WW_EXPAND_PREPARE_V2=0 P2:WW_PDL=1 C > "$S/L3.out" 2>&1 < /dev/null &
sleep 20
env -u SHELLOPTS bash "$S/l3_hold.sh" "$S/L3" > "$S/l3_hold.out" 2>&1
log "l3_hold rc=$?"
for _ in $(seq 1 120); do [ -e "$S/L3/DONE" ] && break; sleep 10; done
rm -rf "$S/L3/prefix-scratch"
log "L3 done rc=$(cat "$S/L3/DONE" 2>/dev/null); Xid $(xid); /home free $(df -h --output=avail /home | tail -1); production: $(docker ps --format '{{.Names}} {{.Image}}' | grep '^white-whale ')"
