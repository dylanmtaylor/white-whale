#!/bin/bash
# Session AC, boot B (plans/planning-cold-plan.md step 3, "boot B"): held, BOOT_ENV WW_COLD_PLAN=/plans/cold-planning.json
# WW_PREFIX_TURN_STEPS=1 (the same turn-step setting as boot V, so the T = 1 texts compare), PRIME=cold, harness arm C
# (phases c1, plan1): prime = PRIME_REF, coding prime = A1_TURN1, plan1 within the boot. Here:
# 1. Identity: planning greedy, 4 tasks = c72046787758 (boot V's g0; cold-plan experts take the ring path in prompts).
# 2. Planning T = 1, halves A + B: per seed W (discarded) then P (the planning-weighted plan); SEEDS (default both).
#    Per-task hashes must equal boot V's control hashes at the seed (decode is bit-exact).
# 3. Coding guard right after planning: C6 404k long_decode --rounds 4, misses per step (against boot V's cg-C).
D=$1; O=$D/runs; mkdir -p "$O"
. "$(dirname "$0")/common.sh"
APP=(timeout 900 python3 -I "$ROOT/tools/app_build.py" --base "$B" --log-cmd "docker logs -t --since {since} white-whale-bench")
HIST=$ROOT/benchmarks/results/agents/vllm-gap-coding-20261205/histories.json
LD=(timeout 1200 uv run -q --with tokenizers==0.22.2 python "$ROOT/tools/long_decode.py" --histories "$HIST" --clients 6 --output 768 --base "$B")
HALF_A=plan-configurator-state,plan-rust-async
HALF_B=plan-fastapi-review,plan-dashboard-spec
summ() { python3 -I "$S/summ.py" "$O" "$1"; }
wait_hold; xid_check "at hold start"
log "holding; /home free $(df -h --output=avail /home | tail -1)"
curl -s -m 30 "${H[@]}" "$B/admin/flags" > "$O/flags-boot.json"
log "boot flags: $(python3 -I -c 'import json,sys; f=json.load(open(sys.argv[1]))["flags"]; print({k: f.get(k) for k in ("WW_COLD_PLAN","WW_PREFIX_TURN_STEPS","WW_DRAFT_BATCH_SELECT")})' "$O/flags-boot.json" 2>&1)"
for h in g1:plan-configurator-state,plan-fastapi-review g2:plan-rust-async,plan-dashboard-spec; do
    n=${h%%:*}; t=${h#*:}
    run "gb-$n" "${APP[@]}" --tasks "$t" --history 40000 --transcripts "$O/transcripts-gb-$n"
    log "gb-$n $(summ "gb-$n")"
done
for s in ${SEEDS:-1000 20261210}; do
    [ -e "$S/B.skip-$s" ] && { log "seed $s skipped ($S/B.skip-$s)"; continue; }
    i=0
    for arm in W P; do
        tag="s$s-$i-$arm"; i=$((i + 1))
        for h in A B; do
            [ $h = A ] && t=$HALF_A || t=$HALF_B
            run "t1-$h-$tag" "${APP[@]}" --tasks $t --temperature 1 --seed-base $s
            log "t1-$h-$tag $(summ "t1-$h-$tag")"
        done
    done
done
touch "$O/BRACKET-DONE"
run cg-P "${LD[@]}" --rounds 4
log "cg-P $(summ cg-P) $(tail -1 "$O/cg-P.jsonl" | cut -c1-200)"
metrics > "$O/metrics-end.json"
docker logs white-whale-bench 2>&1 | grep -n -i -E 'panic|fatal|illegal|CUDA error|terminating worker|Warp MMU|timeout|order violation|disabled for|cold plan|cold_plan' | head -40 > "$O/fatal-grep.txt"
log "grep lines: $(wc -l < "$O/fatal-grep.txt"); xid=$(xid)"
touch "$O/ALL-DONE"
release "all runs done" 0
