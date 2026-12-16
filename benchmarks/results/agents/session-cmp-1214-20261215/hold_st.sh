#!/bin/bash
# Stats boot hold (from session pack-1214's hold_st.sh; docs/notes/pinned-draft-experts-2026-12-15.md section 5, stage S).
# Workloads, each followed by a copy of the cumulative WW_EXPERT_STATS file (70 s after it ends: the engine rewrites it
# every 60 s); stats_diff.py gives each workload's counts, including draft_misses (drafter slot uploads per stage and
# expert). /metrics before/after each run give decode_moe draft_uploads_pinned / _pageable per batch step (summ.py).
#   1 planning C1 T = 1 halves A + B, seed base 1000;  2 the same at seed base 20261210;
#   3 C1 404k (long_decode --clients 1 --rounds 3; the first round prefills agent 0's 404k prompt cold);
#   4 C6 404k coding (long_decode --clients 6 --rounds 4; five more cold 404k prompts, then decode).
D=$1; O=$D/runs; mkdir -p "$O"
. "$(dirname "$0")/common.sh"
APP=(timeout 900 python3 -I "$ROOT/tools/app_build.py" --base "$B" --log-cmd "docker logs -t --since {since} white-whale-bench")
HIST=$ROOT/benchmarks/results/agents/vllm-gap-coding-20261205/histories.json
LD=(timeout 2400 uv run -q --with tokenizers==0.22.2 python "$ROOT/tools/long_decode.py" --histories "$HIST" --output 768 --base "$B")
summ() { python3 -I "$S/summ.py" "$O" "$1"; }
snap() {
    sleep 70
    docker run --rm -v "$D/prefix-scratch:/p:ro" -v "$O:/o" alpine sh -c "cp /p/expert-stats.json /o/stats-$1.json && chmod 644 /o/stats-$1.json" \
        || release "stats copy $1 failed" 7
    log "stats snapshot $1: $(stat -c %s "$O/stats-$1.json") bytes"
}
wait_hold; xid_check "at hold start"
log "ST holding; /home free $(df -h --output=avail /home | tail -1)"
acurl -m 30 "$B/admin/flags" > "$O/flags-boot.json"
for s in 1000 20261210; do
    run "t1-A-s$s" "${APP[@]}" --tasks plan-configurator-state,plan-rust-async --temperature 1 --seed-base $s
    log "ST t1-A-s$s $(summ "t1-A-s$s")"
    run "t1-B-s$s" "${APP[@]}" --tasks plan-fastapi-review,plan-dashboard-spec --temperature 1 --seed-base $s
    log "ST t1-B-s$s $(summ "t1-B-s$s")"
    snap "planning-s$s"
done
run c1 "${LD[@]}" --clients 1 --rounds 3
log "ST c1 $(summ c1)"
snap c1
run c6 "${LD[@]}" --clients 6 --rounds 4
log "ST c6 $(summ c6)"
snap c6
cd "$O" && {
    python3 -I "$S/stats_diff.py" stats-planning-s1000.json planning-s1000.json
    python3 -I "$S/stats_diff.py" stats-planning-s20261210.json stats-planning-s1000.json planning-s20261210.json
    python3 -I "$S/stats_diff.py" stats-c1.json stats-planning-s20261210.json c1.json
    python3 -I "$S/stats_diff.py" stats-c6.json stats-c1.json c6.json
} > "$O/stats-diff.txt" 2>&1
log "ST stats: $(tr '\n' '|' < "$O/stats-diff.txt")"
metrics > "$O/metrics-end.json"
docker logs white-whale-bench 2>&1 | grep -n -i -E 'panic|fatal|illegal|CUDA error|terminating worker|Warp MMU|timeout|engine down|out of memory' | head -40 > "$O/fatal-grep.txt"
docker logs -t white-whale-bench 2>&1 | gzip > "$O/server.log.gz"
log "ST fatal-grep lines: $(wc -l < "$O/fatal-grep.txt"); xid=$(xid)"
touch "$O/ALL-DONE"
release "all runs done" 0
