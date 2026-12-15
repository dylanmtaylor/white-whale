#!/bin/bash
# Stats boot (production settings + harness pins, PRIME=none, BOOT_ENV WW_EXPERT_STATS=/prefix/expert-stats.json; the
# g1 recipe of docs/notes/planning-gap-round2-2026-12-13.md with all four workloads on one boot): after each workload
# wait 70 s (the file is rewritten every 60 s) and copy the cumulative file out of the root-owned tier; stats_diff.py
# then gives each workload's counts:
#   1 planning C1 T = 1 halves A + B, seed 1000;  2 the same at seed 20261210;  3 the app fixture default set (five
#   tasks, C1, greedy, v2 defaults);  4 coding: six cold 404k prompts + C6 decode (long_decode --rounds 6).
D=$1; O=$D/runs; mkdir -p "$O"
. "$(dirname "$0")/common.sh"
APP=(timeout 900 python3 -I "$ROOT/tools/app_build.py" --base "$B" --log-cmd "docker logs -t --since {since} white-whale-bench")
APPL=(timeout 2400 python3 -I "$ROOT/tools/app_build.py" --base "$B" --log-cmd "docker logs -t --since {since} white-whale-bench")
HIST=$ROOT/benchmarks/results/agents/vllm-gap-coding-20261205/histories.json
LD=(timeout 2400 uv run -q --with tokenizers==0.22.2 python "$ROOT/tools/long_decode.py" --histories "$HIST" --clients 6 --output 768 --base "$B")
summ() { python3 -I "$S/summ.py" "$O" "$1"; }
snap() {
    sleep 70
    docker run --rm -v "$D/prefix-scratch:/p:ro" -v "$O:/o" alpine sh -c "cp /p/expert-stats.json /o/stats-$1.json && chmod 644 /o/stats-$1.json" \
        || release "stats copy $1 failed" 7
    log "stats snapshot $1: $(ls -la "$O/stats-$1.json" | awk '{print $5}') bytes"
}
wait_hold; xid_check "at hold start"
log "ST holding; /home free $(df -h --output=avail /home | tail -1)"
acurl -m 30 "$B/admin/flags" > "$O/flags-boot.json"
for s in 1000 20261210; do
    run "t1-A-s$s" "${APP[@]}" --tasks plan-configurator-state,plan-rust-async --temperature 1 --seed-base $s
    log "ST t1-A-s$s $(summ "t1-A-s$s")"
    run "t1-B-s$s" "${APP[@]}" --tasks plan-fastapi-review,plan-dashboard-spec --temperature 1 --seed-base $s
    log "ST t1-B-s$s $(summ "t1-B-s$s")"
    snap "1-planning-s$s"
done
run app "${APPL[@]}"
log "ST app $(summ app)"
snap 3-app
run coding "${LD[@]}" --rounds 6
log "ST coding $(summ coding)"
snap 4-coding
cd "$O" && {
    python3 -I "$S/stats_diff.py" stats-1-planning-s1000.json planning-s1000.json
    python3 -I "$S/stats_diff.py" stats-1-planning-s20261210.json stats-1-planning-s1000.json planning-s20261210.json
    python3 -I "$S/stats_diff.py" stats-3-app.json stats-1-planning-s20261210.json app.json
    python3 -I "$S/stats_diff.py" stats-4-coding.json stats-3-app.json coding.json
} > "$O/stats-diff.txt" 2>&1
log "ST stats: $(tr '\n' '|' < "$O/stats-diff.txt")"
metrics > "$O/metrics-end.json"
docker logs white-whale-bench 2>&1 | grep -n -i -E 'panic|fatal|illegal|CUDA error|terminating worker|Warp MMU|timeout|engine down|out of memory' | head -20 > "$O/fatal-grep.txt"
log "ST fatal-grep lines: $(wc -l < "$O/fatal-grep.txt"); xid=$(xid)"
touch "$O/ALL-DONE"
release "all runs done" 0
