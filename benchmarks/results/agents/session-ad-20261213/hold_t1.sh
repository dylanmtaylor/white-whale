#!/bin/bash
# Session AD step 4 (hop + verify re-measure), on a held boot (C: white-whale:a6c6072, X: white-whale:4c1fe9e; both
# production.env + harness pins, BOOT_ENV WW_PREFIX_TURN_STEPS=1, PRIME=cold, harness arm C with phases c1, plan1 first,
# as session AC's boot V). Planning C1 T = 1, halves A + B per arm: W (seed 1000, discarded), M (seed 1000),
# M (seed 20261210). Texts must equal session AC's control texts at the seed (decode is bit-exact across the images).
# usage: hold_t1.sh DIR ARM [keep]   (keep: do not release the hold at the end)
D=$1; ARM=$2; KEEP=${3:-}
. "$(dirname "$0")/common.sh"
O=$D/runs; mkdir -p "$O"
APP=(timeout 900 python3 -I "$ROOT/tools/app_build.py" --base "$B" --log-cmd "docker logs -t --since {since} white-whale-bench")
HALF_A=plan-configurator-state,plan-rust-async
HALF_B=plan-fastapi-review,plan-dashboard-spec
summ() { python3 -I "$S/summ.py" "$O" "$1"; }
wait_hold; xid_check "at hold start"
log "$ARM holding; /home free $(df -h --output=avail /home | tail -1)"
acurl -m 30 "$B/admin/flags" > "$O/flags-boot.json"
metrics > "$O/metrics-hold-start.json"
i=0
for sa in 1000:W 1000:$ARM 20261210:$ARM; do
    s=${sa%%:*}; a=${sa#*:}; tag="s$s-$i-$a"; i=$((i + 1))
    for h in A B; do
        [ $h = A ] && t=$HALF_A || t=$HALF_B
        run "t1-$h-$tag" "${APP[@]}" --tasks $t --temperature 1 --seed-base $s
        log "t1-$h-$tag $(summ "t1-$h-$tag")"
    done
done
metrics > "$O/metrics-t1-end.json"
touch "$O/T1-DONE"
[ -n "$KEEP" ] && exit 0
docker logs white-whale-bench 2>&1 | grep -n -i -E 'panic|fatal|illegal|CUDA error|terminating worker|Warp MMU|timeout|order violation|disabled for|engine down' | head -40 > "$O/fatal-grep.txt"
log "$ARM fatal-grep lines: $(wc -l < "$O/fatal-grep.txt"); xid=$(xid)"
touch "$O/ALL-DONE"
release "all runs done" 0
