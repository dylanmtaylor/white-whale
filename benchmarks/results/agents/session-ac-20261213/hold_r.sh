#!/bin/bash
# Session AC, boot R (image white-whale:adeeecf; production settings + harness pins, PRIME=cold). The harness arms
# C D:WW_RESIDENT_DISPATCH=1 C (phases c6, c1, plan1) ran first: G-0 on the image (prime PRIME_REF, coding prime A1,
# C6 rows A1, C1 3/3, plan1) and G1 of plans/resident-dispatch.md. Here, the review's gate 4 (10-minute C6 stress):
# C6 404k long_decode with WW_RESIDENT_DISPATCH=1 20 rounds, flipped off at an idle point for 10 rounds, flipped on
# again at an idle point for 20 rounds (~10 min with the flag on). C6 evicts ~50-70 experts per step by itself
# (session AB: evictions = misses, 97-101k per 1.35-2.1k steps at the full 80 GiB budget). /metrics sampled every 5 s
# (sampler.py: expert_cache slot counts, resident_dispatch counters). Pass: unserved routes 0, promotions and miss
# routes > 0, no "missing LRU slot" line, no Xid, resident experts <= capacity and above_budget 0 throughout, every
# wave = A1.
D=$1; O=$D/runs; mkdir -p "$O"
. "$(dirname "$0")/common.sh"
HIST=$ROOT/benchmarks/results/agents/vllm-gap-coding-20261205/histories.json
LD=(timeout 1500 uv run -q --with tokenizers==0.22.2 python "$ROOT/tools/long_decode.py" --histories "$HIST" --clients 6 --output 768 --base "$B")
summ() { python3 -I "$S/summ.py" "$O" "$1"; }
vflip() {
    local n
    for n in 1 2 3 4 5 6; do
        python3 -I "$ROOT/benchmarks/harness/warm_bracket.py" flip --base "$B" "$2" > "$O/flip-$1.json" 2>&1 && break
        [ $n = 6 ] && release "flip $1 failed: $(tail -2 "$O/flip-$1.json")" 8
        sleep 20
    done
    curl -s -m 30 "${H[@]}" "$B/admin/flags" > "$O/flags-$1.json"
    log "flip $1 (try $n): $(python3 -I -c 'import json,sys; f=json.load(open(sys.argv[1]))["flags"]; print({k: f.get(k) for k in ("WW_RESIDENT_DISPATCH","WW_DECODE_FUSE","WW_PREFIX_TURN_STEPS")})' "$O/flags-$1.json" 2>&1)"
}
wait_hold; xid_check "at hold start"
log "holding; /home free $(df -h --output=avail /home | tail -1)"
curl -s -m 30 "${H[@]}" "$B/admin/flags" > "$O/flags-boot.json"
# G-0 planning greedy on the image (production flags, harness pins: turn steps 0): 2bb91304ddcd
vflip g0 C
APP=(timeout 900 python3 -I "$ROOT/tools/app_build.py" --base "$B" --log-cmd "docker logs -t --since {since} white-whale-bench")
for h in g1:plan-configurator-state,plan-fastapi-review g2:plan-rust-async,plan-dashboard-spec; do
    n=${h%%:*}; t=${h#*:}
    run "gz-$n" "${APP[@]}" --tasks "$t" --history 40000 --transcripts "$O/transcripts-gz-$n"
    log "gz-$n $(summ "gz-$n")"
done
python3 -I "$S/sampler.py" "$B" "$O/samples.jsonl" "$O/STOP-SAMPLER" &
SP=$!
vflip on1 'D:WW_RESIDENT_DISPATCH=1'
run st-on1 "${LD[@]}" --rounds 20
log "st-on1 $(summ st-on1)"
vflip off C
run st-off "${LD[@]}" --rounds 10
log "st-off $(summ st-off)"
vflip on2 'D:WW_RESIDENT_DISPATCH=1'
run st-on2 "${LD[@]}" --rounds 20
log "st-on2 $(summ st-on2)"
vflip end C
touch "$O/STOP-SAMPLER"; sleep 6; kill $SP 2>/dev/null
metrics > "$O/metrics-end.json"
docker logs white-whale-bench 2>&1 | grep -c 'missing LRU slot' > "$O/missing-lru.txt"
docker logs white-whale-bench 2>&1 | grep -n -i -E 'panic|fatal|illegal|CUDA error|terminating worker|Warp MMU|missing LRU|order violation|disabled for|unserved' | head -40 > "$O/fatal-grep.txt"
log "missing LRU lines: $(cat "$O/missing-lru.txt"); fatal-grep lines: $(wc -l < "$O/fatal-grep.txt"); xid=$(xid)"
touch "$O/ALL-DONE"
release "all runs done" 0
