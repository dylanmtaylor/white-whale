#!/bin/bash
# Session X, one burst arm on a held cold boot (emptied private tier, PRIME=none, harness pins
# WW_PREFIX_TURN_STEPS=0). Plan burst-order-bracket.md section 8 (session W's procedure, section 2), plus:
# - ESSAYS=1: the 400k essays' two passes (long_ctx.sh SERVER=external WORDS=127000 WAVES=2, as BENCHMARKS row 9;
#   coordinator addition from docs/notes/context-restore-400k-2026-12-13.md section 5), fincore before pass 2;
# - OWN=1: the multi-turn own-output check (plan 8.2 block 2, review C1): WW_PREFIX_TURN_STEPS=1 (production) by
#   flip (+ WW_IDLE_OWN_OUTPUT=1: the harness pins it to 0), then six concurrent ~400k agent sessions (app_build planning-tools, distinct histories, tools + thinking,
#   tool / user delays so idle replays run); per request the restore kind and tier from the engine log.
# - CLOSED=1 (block 3): benchmarks/harness/turn_ttft.py closed-loop at six clients, one planning-tools task, 40k
#   history, T=1 seed-base 1000 (the brief's user-facing agent-turn fixture), soft.
# The essays and the own-output run are soft: a failure is logged, the arm's gated C6 data stay valid.
D=$1; ARM=$2; O=$D/runs; mkdir -p "$O"
. "$(dirname "$0")/common.sh"
run_soft() {
    local tag=$1; shift
    alive "before $tag"
    metrics > "$O/metrics-$tag-before.json"
    log "start $tag (soft)"
    "$@" > "$O/$tag.jsonl" 2> "$O/$tag.err"; local rc=$?
    metrics > "$O/metrics-$tag-after.json"
    log "end $tag rc=$rc"
    xid_check "after $tag"
}
wait_hold; xid_check "at hold start"
log "holding $ARM; /home free $(df -h --output=avail /home | tail -1)"
curl -s -m 30 "${H[@]}" "$B/admin/flags" > "$O/flags-boot.json"
free -g > "$O/free-boot.txt"
warmup
cd "$ROOT/tools" || exit 9
run prime timeout 590 uv run -q --with tokenizers==0.22.2 python six_streams.py --seed 26611502719397 --input 404000 --output 128 --rounds 1 --base "$B"
run c6 timeout 590 uv run -q --with tokenizers==0.22.2 python long_decode.py --histories ../benchmarks/results/agents/vllm-gap-coding-20261205/histories.json --clients 6 --output 768 --rounds 2 --base "$B"
docker logs white-whale-bench 2>&1 | grep -E 'prefix tier=|prompt_order|prefix share|kept out|evict' > "$O/tier-lines.txt"
free -g > "$O/free-c6.txt"
if [ "${PROBE:-0}" = 1 ]; then
    for s in 730001 730011; do
        run "probe-$s" timeout 590 python3 -I "$ROOT/benchmarks/results/agents/r82-20261208/agents_probe.py" --seed $s --base "$B"
    done
fi
if [ "${ESSAYS:-0}" = 1 ]; then
    E=$O/essays; mkdir -p "$E"
    run_soft essay1 env -u SHELLOPTS SERVER=external WORDS=127000 WAVES=2 WW_BENCH_OUT="$E" WW_SESSION_DIR="$E" timeout 590 bash "$ROOT/benchmarks/harness/long_ctx.sh" "$ARM-400k"
    free -g > "$O/free-essay1.txt"
    find "$D/prefix-scratch" -name '*.kv' -size +700M -newer "$O/metrics-essay1-before.json" -exec fincore --bytes {} + > "$O/fincore-essay1.txt" 2>&1
    run_soft essay2 env -u SHELLOPTS SERVER=external WORDS=127000 WAVES=2 WW_BENCH_OUT="$E" WW_SESSION_DIR="$E" timeout 590 bash "$ROOT/benchmarks/harness/long_ctx.sh" "$ARM-400k2"
    docker logs -t white-whale-bench 2>&1 | grep -E 'prefix tier=|prefix grid restore=|"event":"kv_restore"|prefill tokens=4' > "$O/essay-restores.log"
fi
if [ "${OWN:-0}" = 1 ]; then
    sleep 5
    if python3 -I "$ROOT/benchmarks/harness/warm_bracket.py" flip --base "$B" "T:WW_PREFIX_TURN_STEPS=1,WW_IDLE_OWN_OUTPUT=1" > "$O/flip-own.json" 2>&1; then
    curl -s -m 30 "${H[@]}" "$B/admin/flags" > "$O/flags-own.json"; log "flip own ok"
    run_soft own timeout 590 python3 -I "$ROOT/tools/app_build.py" --base "$B" --clients 6 --history 400000 \
        --tasks plan-configurator-state-tools --max-tokens 768 --requests-per-turn 2 --tool-delay 8 --user-delay 12 \
        --log-cmd "docker logs -t --since {since} white-whale-bench"
    else log "flip own refused: $(tail -2 "$O/flip-own.json")"; fi
    docker logs -t white-whale-bench 2>&1 | grep -E 'prefix tier=|prefix grid restore=|own-output replay|kept out' > "$O/own-lines.txt"
fi
if [ "${CLOSED:-0}" = 1 ]; then
    run_soft closed timeout 590 python3 -I "$ROOT/benchmarks/harness/turn_ttft.py" closed-loop --base "$B" --clients 6 \
        --tasks plan-configurator-state-tools --history 40000 --user-delay 2 --temperature 1 --seed-base 1000 \
        --log-cmd "docker logs -t --since {since} white-whale-bench"
fi
free -g > "$O/free-end.txt"
docker logs white-whale-bench 2>&1 | gzip > "$O/server.log.gz"
docker logs white-whale-bench 2>&1 | grep -n -i -E 'panic|fatal|illegal|CUDA error|terminating worker|Warp MMU|timeout' | head -20 > "$O/fatal-grep.txt"
log "fatal-grep lines: $(wc -l < "$O/fatal-grep.txt"); xid=$(xid)"
touch "$O/ALL-DONE"
release "all runs done" 0
