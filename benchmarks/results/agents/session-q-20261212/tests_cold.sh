#!/bin/bash
# Session Q: the decode-graph and expert-balance e2e identity tests again with every arm cold (production.env,
# prefix RAM tier 0 MiB, see gpu_tests.sh), in one production-down window; production restored at the end.
ROOT=/home/theo/llm/white-whale; cd "$ROOT" || exit 2
S=$ROOT/benchmarks/results/agents/session-q-20261212
log() { echo "$(date -Is) $*" >> "$S/tests_cold.log"; }
for i in $(seq 1 60); do python3 -I "$S/idle_check.py" >> "$S/tests_cold.log" 2>&1 && break; sleep 30; done
python3 -I "$S/idle_check.py" > /dev/null 2>&1 || { log "production busy: giving up"; exit 3; }
python3 tools/ww down >> "$S/tests_cold.log" 2>&1
for t in graph-cold balance-synth-cold balance-prod-cold; do
        BALANCE_PLAN=/tmp/balance-synth.json env -u SHELLOPTS bash "$S/gpu_tests.sh" $t; rc=$?
    log "$t (cold arms) rc=$rc"
    [ $rc = 95 ] && { log "new Xid: stop"; break; }
done
python3 tools/ww up >> "$S/tests_cold.log" 2>&1
log "production: $(docker ps --format '{{.Names}} {{.Image}} {{.Status}}' | grep '^white-whale ')"
