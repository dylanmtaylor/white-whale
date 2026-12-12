#!/bin/bash
# Session Q step 2 orchestrator: wait for an idle production, GPU tests (split), then the warm bracket boot on
# white-whale:cc596d8 (WW_PREFIX_TURN_STEPS=1 boot = G-0 flags off) with HOLD=1 and s2_hold.sh against it.
ROOT=/home/theo/llm/white-whale; cd "$ROOT" || exit 2
S=$ROOT/benchmarks/results/agents/session-q-20261212
log() { echo "$(date -Is) $*" >> "$S/step2.log"; }
for i in $(seq 1 60); do python3 -I "$S/idle_check.py" >> "$S/step2.log" 2>&1 && break; sleep 30; done
python3 -I "$S/idle_check.py" > /dev/null 2>&1 || { log "production busy for 30 min: giving up"; exit 3; }
if [ "${SKIP_TESTS:-0}" != 1 ]; then
    log "tests: split (stopping production)"
    STOP=1 env -u SHELLOPTS bash "$S/gpu_tests.sh" split; rc=$?
    log "tests split rc=$rc"
    if [ $rc != 0 ]; then
        log "split tests failed: restoring production"; python3 tools/ww up >> "$S/step2.log" 2>&1; exit 4
    fi
fi
log "bracket boot"
WW_IMAGE=white-whale:cc596d8 STOP_PRODUCTION=1 HOLD=1 PRIME=cold BOOT_ENV="WW_PREFIX_TURN_STEPS=1" \
    PHASES=c6,c1,25k,plan1,needle RESTORE=always RESTORE_IF_EXPIRED=1 HOLD_MAX_S=16200 WW_BENCH_OUT=$S/S2 \
    setsid nohup env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh C X1:WW_SPEC_VERIFY_SPLIT=32,WW_SPEC_SAMPLING_DEVICE=1 C \
    > "$S/S2.out" 2>&1 < /dev/null &
sleep 20
env -u SHELLOPTS bash "$S/s2_hold.sh" "$S/S2" > "$S/s2_hold.out" 2>&1
log "s2_hold rc=$?"
for _ in $(seq 1 120); do [ -e "$S/S2/DONE" ] && break; sleep 10; done
log "bracket done rc=$(cat "$S/S2/DONE" 2>/dev/null); production: $(docker ps --format '{{.Names}} {{.Image}}' | grep '^white-whale ')"
