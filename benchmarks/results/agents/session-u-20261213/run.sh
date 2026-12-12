#!/bin/bash
# Session U: one held boot of white-whale:e2b992d (origin/main e2b992d1, PDL merged default-off) at production
# settings (nine flags; BOOT_ENV=WW_PREFIX_TURN_STEPS=1). Harness arms C P C (phases c1, plan1: plan1 greedy identity
# and C1 404k on P against C); prime + coding prime + C arm = G-0 (PRIME_REF, A1_TURN1, C1 hashes); then hold.sh:
# G-0 planning greedy digest (flag off), planning C1 T = 1 C P C P C at seeds 1000 and 20261210.
# RESTORE=always: the bracket's exit trap restores production; this script's EXIT trap re-checks it.
cd /home/theo/llm/white-whale || exit 2
S=$PWD/benchmarks/results/agents/session-u-20261213; O=$S/U
log() { echo "$(date -Is) $*" >> "$S/run.log"; }
xid() { journalctl -k -b 2>/dev/null | grep -ci xid; }
final() {
    for _ in $(seq 1 90); do [ -e "$O/DONE" ] || [ ! -e "$O" ] && break; sleep 10; done
    rm -rf "$O/prefix-scratch"
    if ! docker ps --format '{{.Names}}' | grep -qx white-whale; then log "production not up at exit: tools/ww up"; python3 tools/ww up >> "$S/run.log" 2>&1; fi
    log "end: Xid $(xid); /home free $(df -h --output=avail /home | tail -1); production: $(docker ps --format '{{.Names}} {{.Image}} {{.Status}}' | grep '^white-whale ')"
}
trap final EXIT
log "start; Xid $(xid); /home free $(df -h --output=avail /home | tail -1)"
for _ in $(seq 1 60); do python3 -I "$S/idle_check.py" >> "$S/idle.log" 2>&1 && break; sleep 30; done
python3 -I "$S/idle_check.py" > /dev/null 2>&1 || { log "production busy for 30 min"; exit 3; }
for _ in $(seq 1 120); do flock -n /tmp/ds4-gpu-job.lock true && break; sleep 5; done
log "boot (production stopped by the harness)"
WW_IMAGE=white-whale:e2b992d STOP_PRODUCTION=1 HOLD=1 PRIME=cold PHASES=c1,plan1 RESTORE=always \
    BOOT_ENV="WW_PREFIX_TURN_STEPS=1" RESTORE_IF_EXPIRED=1 HOLD_MAX_S=12600 WW_BENCH_OUT=$O \
    setsid nohup env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh C P:WW_PDL=1 C > "$S/U.out" 2>&1 < /dev/null &
sleep 20
env -u SHELLOPTS bash "$S/hold.sh" "$O" > "$S/hold.out" 2>&1
log "hold.sh rc=$?"
for _ in $(seq 1 120); do [ -e "$O/DONE" ] && break; sleep 10; done
log "bracket done rc=$(cat "$O/DONE" 2>/dev/null)"
