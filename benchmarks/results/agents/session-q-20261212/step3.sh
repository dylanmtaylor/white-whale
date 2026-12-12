#!/bin/bash
# Session Q step 3 orchestrator (benchmarks/harness/plans/decode-graph-50k.md steps 0 and 1): wait for an idle
# production, GPU identity test cuda_e2e_decode_graph_identity, then one WW_DECODE_GRAPH=2 boot of
# white-whale:cc596d8 (hop fusion, upload stream and prompt buffer release refused by the boot) with the guard
# arms E C E C and HOLD=1, and s3_hold.sh for planning T = 1 + plan1. Production restored by the bracket's trap.
ROOT=/home/theo/llm/white-whale; cd "$ROOT" || exit 2
S=$ROOT/benchmarks/results/agents/session-q-20261212
log() { echo "$(date -Is) $*" >> "$S/step3.log"; }
for i in $(seq 1 60); do python3 -I "$S/idle_check.py" >> "$S/step3.log" 2>&1 && break; sleep 30; done
python3 -I "$S/idle_check.py" > /dev/null 2>&1 || { log "production busy for 30 min: giving up"; exit 3; }
if [ "${SKIP_TESTS:-0}" != 1 ]; then
    log "test: graph (stopping production)"
    STOP=1 env -u SHELLOPTS bash "$S/gpu_tests.sh" graph; rc=$?
    log "test graph rc=$rc"
    if [ $rc != 0 ]; then
        log "graph identity test failed: restoring production"; python3 tools/ww up >> "$S/step3.log" 2>&1; exit 4
    fi
fi
log "bracket boot"
WW_IMAGE=white-whale:cc596d8 STOP_PRODUCTION=1 HOLD=1 PRIME=cold BOOT_ENV="WW_DECODE_GRAPH=2" \
    PHASES=c6,c1,25k,plan1,needle RESTORE=always RESTORE_IF_EXPIRED=1 HOLD_MAX_S=12600 WW_BENCH_OUT=$S/S3 \
    setsid nohup env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh E1:WW_DECODE_GRAPH=0 C E2:WW_DECODE_GRAPH=0 C \
    > "$S/S3.out" 2>&1 < /dev/null &
sleep 20
env -u SHELLOPTS bash "$S/s3_hold.sh" "$S/S3" > "$S/s3_hold.out" 2>&1
log "s3_hold rc=$?"
for _ in $(seq 1 120); do [ -e "$S/S3/DONE" ] && break; sleep 10; done
log "bracket done rc=$(cat "$S/S3/DONE" 2>/dev/null); production: $(docker ps --format '{{.Names}} {{.Image}}' | grep '^white-whale ')"
