#!/bin/bash
# Session R phase A: G-0 (main image, NO_RESTORE), the PDL probe on the free GPUs, then queue E1 (boot E, ud1, udx1:
# the review's first check). Any failure restores production.
cd /home/theo/llm/white-whale || exit 2
S=$PWD/benchmarks/results/agents/session-r-20261213
log() { echo "$(date -Is) $*" >> "$S/phaseA.log"; }
restore() { log "restore: $1"; python3 tools/ww up >> "$S/phaseA.log" 2>&1; exit 1; }
log "g0 start"; env -u SHELLOPTS bash "$S/g0.sh" >> "$S/phaseA.log" 2>&1 || restore "g0 failed"
log "g0 done: $(cat "$S/G0/plan.done" | paste -sd' ')"
docker ps --format '{{.Names}}' | grep -qx 'white-whale\|white-whale-bench' && restore "a container still runs after G-0"
env -u SHELLOPTS bash "$S/probe.sh" >> "$S/phaseA.log" 2>&1; log "probe done"
WW_IMAGE=white-whale:32cd104 env -u SHELLOPTS bash "$S/queue.sh" E1 "STEP=boot ARM=E" "STEP=ud1 ARM=E" \
    "STEP=ud1 ARM=E RESEND=drop-reasoning RUN=udx1" > "$S/queue-E1.log" 2>&1
log "queue E1 rc=$?"
