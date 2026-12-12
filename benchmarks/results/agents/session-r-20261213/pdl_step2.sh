#!/bin/bash
# Session R PDL plan step 2 (review M3: the merge gate): the PDL image at WW_PDL unset (flag off) against the main
# image, production settings (BOOT_ENV WW_PREFIX_TURN_STEPS=1 as production), one cold-primed boot each, arms C C,
# phases c6,c1,25k,plan1. Order A/B/A: 32cd104, pdl-e89de80, 32cd104 (IMAGES overrides). Production restored only
# after the last boot (NO_RESTORE on the others). Stops on an Xid change.
ROOT=/home/theo/llm/white-whale; cd "$ROOT" || exit 2
S=$ROOT/benchmarks/results/agents/session-r-20261213
log() { echo "$(date -Is) $*" >> "$S/pdl_step2.log"; }
xid() { journalctl -k -b 2>/dev/null | grep -ci xid; }
set -- ${IMAGES:-32cd104 pdl-e89de80 32cd104}
n=$#; i=${START:-0}; n=$((n + i))
for img in "$@"; do
    i=$((i + 1)); tag=P2-$i-$img
    for _ in $(seq 1 60); do python3 -I "$S/idle_check.py" >> "$S/pdl_step2.idle.log" 2>&1 && break; sleep 30; done
    python3 -I "$S/idle_check.py" > /dev/null 2>&1 || { log "production busy for 30 min: giving up"; python3 tools/ww up >> "$S/pdl_step2.log" 2>&1; exit 3; }
    for _ in $(seq 1 60); do flock -n /tmp/ds4-gpu-job.lock true && break; sleep 5; done   # the previous bracket releases the lock after DONE
    nr=1; [ $i = $n ] && nr=${LAST_NO_RESTORE:-0}
    x0=$(xid); log "boot $tag (Xid $x0, NO_RESTORE=$nr)"
    WW_IMAGE=white-whale:$img STOP_PRODUCTION=1 PRIME=cold BOOT_ENV="WW_PREFIX_TURN_STEPS=1" PHASES=c6,c1,25k,plan1 \
        NO_RESTORE=$nr WW_BENCH_OUT=$S/$tag env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh C C > "$S/$tag.out" 2>&1 < /dev/null
    rc=$?; x1=$(xid)
    rm -rf "$S/$tag/prefix-scratch"
    log "$tag rc=$rc Xid $x1; /home free $(df -h --output=avail /home | tail -1); production: $(docker ps --format '{{.Names}} {{.Image}}' | grep '^white-whale ')"
    if [ "$x0" != "$x1" ] || [ $rc != 0 ]; then log "stop"; python3 tools/ww up >> "$S/pdl_step2.log" 2>&1; exit 4; fi
done
log "step 2 done"
