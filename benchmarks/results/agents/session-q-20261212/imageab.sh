#!/bin/bash
# Session Q image guard: white-whale:70dfce5 (production) against white-whale:cc596d8 with production settings
# (BOOT_ENV WW_PREFIX_TURN_STEPS=1 as production), one cold-primed boot each, arms C C, phases c6,c1,25k.
# Order 70dfce5, cc596d8 (IMAGES overrides). Production restored by each bracket's trap.
ROOT=/home/theo/llm/white-whale; cd "$ROOT" || exit 2
S=$ROOT/benchmarks/results/agents/session-q-20261212
log() { echo "$(date -Is) $*" >> "$S/imageab.log"; }
for img in ${IMAGES:-70dfce5 cc596d8}; do
    for i in $(seq 1 60); do python3 -I "$S/idle_check.py" >> "$S/imageab.log" 2>&1 && break; sleep 30; done
    python3 -I "$S/idle_check.py" > /dev/null 2>&1 || { log "production busy for 30 min: giving up"; exit 3; }
    log "boot $img"
    WW_IMAGE=white-whale:$img STOP_PRODUCTION=1 PRIME=cold BOOT_ENV="WW_PREFIX_TURN_STEPS=1" PHASES=c6,c1,25k \
        WW_BENCH_OUT=$S/IMG-$img env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh C C > "$S/IMG-$img.out" 2>&1 < /dev/null
    log "$img rc=$?; production: $(docker ps --format '{{.Names}} {{.Image}}' | grep '^white-whale ')"
done
