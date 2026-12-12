#!/bin/bash
# Session T L1 (flag-off merge gate), ONE arm per invocation (review §7: each cold boot is its own background job):
#   l1_arm.sh <tag> <image> [restore]
# Production settings (BOOT_ENV WW_PREFIX_TURN_STEPS=1 as production), one cold-primed boot, arms C C, phases
# c6,c1,25k,plan1. NO_RESTORE unless the third argument is "restore". Waits for an idle production and the GPU lock.
ROOT=/home/theo/llm/white-whale; cd "$ROOT" || exit 2
S=$ROOT/benchmarks/results/agents/session-t-20261213
tag=$1; img=$2; nr=1; [ "${3:-}" = restore ] && nr=0
log() { echo "$(date -Is) $*" >> "$S/l1.log"; }
xid() { journalctl -k -b 2>/dev/null | grep -ci xid; }
for _ in $(seq 1 60); do python3 -I "$S/idle_check.py" >> "$S/l1.idle.log" 2>&1 && break; sleep 30; done
python3 -I "$S/idle_check.py" > /dev/null 2>&1 || { log "$tag: production busy for 30 min: giving up"; exit 3; }
for _ in $(seq 1 120); do flock -n /tmp/ds4-gpu-job.lock true && break; sleep 5; done
x0=$(xid); log "boot $tag $img (Xid $x0, NO_RESTORE=$nr, /home free $(df -h --output=avail /home | tail -1))"
WW_IMAGE=$img STOP_PRODUCTION=1 PRIME=cold BOOT_ENV="WW_PREFIX_TURN_STEPS=1" PHASES=c6,c1,25k,plan1 \
    NO_RESTORE=$nr WW_BENCH_OUT=$S/$tag env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh C C > "$S/$tag.out" 2>&1 < /dev/null
rc=$?; x1=$(xid)
rm -rf "$S/$tag/prefix-scratch"
log "$tag rc=$rc Xid $x1; /home free $(df -h --output=avail /home | tail -1); production: $(docker ps --format '{{.Names}} {{.Image}}' | grep -E '^white-whale( |-bench)')"
if [ "$x0" != "$x1" ] || [ $rc != 0 ]; then log "$tag stop: restore"; python3 tools/ww up >> "$S/l1.log" 2>&1; touch "$S/FAULT"; exit 4; fi
touch "$S/$tag.ok"
