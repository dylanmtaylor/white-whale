#!/bin/bash
# Session X, boot H (held; production settings, harness pins, BOOT_ENV WW_PREFIX_TURN_STEPS=1 as session W's G-0).
# The harness arms (C R P C; phases c1, plan1; PRIME=cold) ran first: G-0 prime / coding (A1_TURN1) / C1, and the
# runtime switch of WW_PREFIX_EVICT=chain and WW_PREFIX_PROTECT_LAST=1 (identity on c1 / plan1).
# Here: G-0 planning greedy (4 tasks, digest c72046787758 = d270793ab7a6 / 0599cd31d267 / 458c6f3c5ae2 / ff26ebf2dfeb).
D=$1; O=$D/runs; mkdir -p "$O"
. "$(dirname "$0")/common.sh"
APP=(timeout 590 python3 -I "$ROOT/tools/app_build.py" --base "$B" --log-cmd "docker logs -t --since {since} white-whale-bench")
wait_hold; xid_check "at hold start"
log "holding; /home free $(df -h --output=avail /home | tail -1)"
flip g0 C
for h in g1:plan-configurator-state,plan-fastapi-review g2:plan-rust-async,plan-dashboard-spec; do
    n=${h%%:*}; t=${h#*:}
    run "g0-$n" "${APP[@]}" --tasks "$t" --history 40000 --transcripts "$O/transcripts-g0-$n"
    log "g0-$n hashes $(tail -1 "$O/g0-$n.jsonl" | python3 -I -c 'import json,sys; s=json.load(sys.stdin); print({k: v[:12] for k, v in (s.get("hashes") or {}).items()})')"
done
curl -s -m 20 "${H[@]}" "$B/metrics" > "$O/metrics-end.json"
docker logs white-whale-bench 2>&1 | grep -n -i -E 'panic|fatal|illegal|CUDA error|terminating worker|Warp MMU|timeout' | head -20 > "$O/fatal-grep.txt"
log "fatal-grep lines: $(wc -l < "$O/fatal-grep.txt"); xid=$(xid)"
touch "$O/ALL-DONE"
release "all runs done" 0
