#!/bin/bash
# Session AA, boot ST (held stats boot; production flags + harness pins, PRIME=none,
# BOOT_ENV WW_EXPERT_STATS=/prefix/expert-stats.json; plan planning-cold-plan.md step 1):
# 1. planning C1 T = 1 half A and half B at seed 20261210 (the hold-out counts), wait 70 s, copy the stats file out of
#    the root-owned prefix tier;
# 2. then G-0 planning greedy with the harness pins (WW_PREFIX_TURN_STEPS=0): 4 tasks, digest 2bb91304ddcd
#    (bd69ad3e1899 / f2c88bd52bba / 2c10e19dcca4 / 276dd8351570), after the copy so it stays out of the stats file.
D=$1; O=$D/runs; mkdir -p "$O"
. "$(dirname "$0")/common.sh"
APP=(timeout 590 python3 -I "$ROOT/tools/app_build.py" --base "$B" --log-cmd "docker logs -t --since {since} white-whale-bench")
wait_hold; xid_check "at hold start"
log "holding; /home free $(df -h --output=avail /home | tail -1)"
curl -s -m 30 "${H[@]}" "$B/admin/flags" > "$O/flags-boot.json"
run t1-A "${APP[@]}" --tasks plan-configurator-state,plan-rust-async --temperature 1 --seed-base 20261210
run t1-B "${APP[@]}" --tasks plan-fastapi-review,plan-dashboard-spec --temperature 1 --seed-base 20261210
sleep 70
docker run --rm -v "$D/prefix-scratch:/p:ro" -v "$O:/o" alpine sh -c 'cp /p/expert-stats.json /o/ && chmod 644 /o/expert-stats.json' \
    || release "stats copy failed" 7
log "stats: $(ls -la "$O/expert-stats.json")"
for h in g1:plan-configurator-state,plan-fastapi-review g2:plan-rust-async,plan-dashboard-spec; do
    n=${h%%:*}; t=${h#*:}
    run "g0-$n" "${APP[@]}" --tasks "$t" --history 40000
    log "g0-$n hashes $(tail -1 "$O/g0-$n.jsonl" | python3 -I -c 'import json,sys; s=json.load(sys.stdin); print({k: v[:12] for k, v in (s.get("hashes") or {}).items()})')"
done
metrics > "$O/metrics-end.json"
docker logs white-whale-bench 2>&1 | grep -n -i -E 'panic|fatal|illegal|CUDA error|terminating worker|Warp MMU|timeout' | head -20 > "$O/fatal-grep.txt"
log "fatal-grep lines: $(wc -l < "$O/fatal-grep.txt"); xid=$(xid)"
touch "$O/ALL-DONE"
release "all runs done" 0
