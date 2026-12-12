#!/bin/bash
# Session Q step 4b (benchmarks/harness/plans/expert-balance.md step 1): on a held stats boot of white-whale:cc596d8
# (PRIME=none, WW_EXPERT_STATS=/prefix/expert-stats.json, production flags + harness pins): planning T = 1 half A
# and half B at seed 1000, then one 25k C6 wave plus a second one (the stats file is written at most every 60 s),
# copy the stats file out of the (root-owned) prefix tier, release. Usage: s4_stats.sh HOLD_DIR
ROOT=/home/theo/llm/white-whale
B=${WW_BASE:-http://127.0.0.1:8001}
D=$1; O=$D/runs; mkdir -p "$O"
log() { echo "$(date -Is) $*" | tee -a "$O/runs.log"; }
xid() { journalctl -k -b 2>/dev/null | grep -ci xid || true; }
release() { log "release: $1"; touch "$D/RELEASE"; exit "${2:-0}"; }
APP=(timeout 900 python3 -I "$ROOT/tools/app_build.py" --base "$B")
for _ in $(seq 1 120); do [ -e "$D/HOLDING" ] && break; [ -e "$D/DONE" ] && { log "boot ended before hold"; exit 3; }; sleep 10; done
[ -e "$D/HOLDING" ] || { log "no HOLDING"; exit 3; }
X0=519; [ "$(xid)" = "$X0" ] || release "Xid changed at start" 5
run() { local tag=$1; shift; log "start $tag"; "$@" > "$O/$tag.jsonl" 2> "$O/$tag.err"; local rc=$?; log "end $tag rc=$rc"
    [ "$(xid)" = "$X0" ] || release "new Xid after $tag" 5; [ $rc = 0 ] || release "$tag failed" 6; }
run t1-A "${APP[@]}" --tasks plan-configurator-state,plan-rust-async --temperature 1 --seed-base 1000
run t1-B "${APP[@]}" --tasks plan-fastapi-review,plan-dashboard-spec --temperature 1 --seed-base 1000
run e25k-1 bash -c "cd $ROOT/tools && timeout 600 python3 edit_scaling.py --clients 6 --waves 1 --vary 7 --base $B"
sleep 5
run e25k-2 bash -c "cd $ROOT/tools && timeout 600 python3 edit_scaling.py --clients 6 --waves 1 --vary 7 --base $B"
docker run --rm -v "$D/prefix-scratch:/p:ro" -v "$O:/o" alpine sh -c 'cp /p/expert-stats.json /o/ && chmod 644 /o/expert-stats.json' \
    || release "stats copy failed" 7
log "stats: $(ls -la "$O/expert-stats.json")"
touch "$O/ALL-DONE"
release "stats done" 0
