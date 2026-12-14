#!/bin/bash
# Session AC (copied from sessions Y, AB), one context-restore arm on a held cold boot (emptied private tier, PRIME=none).
# Plan: benchmarks/harness/plans/context-restore-bracket.md, "Per arm" steps 1-9 and "Round 3".
# TOKFAST=1: POST WW_TOKENIZER=fast right after the warm-up (the plan's tokeniser flip).
D=$1; ARM=$2; O=$D/runs; mkdir -p "$O"
. "$(dirname "$0")/common.sh"
E=$O/essays; mkdir -p "$E"
essay() { run "$1" env -u SHELLOPTS SERVER=external WORDS=127000 WAVES="$2" WW_BENCH_OUT="$E" WW_SESSION_DIR="$E" \
    timeout 590 bash "$ROOT/benchmarks/harness/long_ctx.sh" "$ARM-$1"; }
wait_hold; xid_check "at hold start"
log "holding $ARM; /home free $(df -h --output=avail /home | tail -1)"
curl -s -m 30 "${H[@]}" "$B/admin/flags" > "$O/flags-boot.json"
free -g > "$O/free-boot.txt"
warmup
if [ "${TOKFAST:-0}" = 1 ]; then
    python3 -I "$ROOT/benchmarks/harness/warm_bracket.py" flip --base "$B" "F:WW_TOKENIZER=fast" > "$O/flip-tok.json" 2>&1 \
        || release "tokenizer flip failed: $(tail -2 "$O/flip-tok.json")" 8
    log "flip WW_TOKENIZER=fast ok"
fi
curl -s -m 30 "${H[@]}" "$B/admin/flags" > "$O/flags-run.json"
essay 400k 2
free -g > "$O/free-p1.txt"
find "$D/prefix-scratch" -name '*.kv' -size +700M -exec fincore --bytes {} + > "$O/fincore-p1.txt" 2>&1
essay 400k2 2
free -g > "$O/free-p2.txt"
essay p3a 0
essay p3b 0
cd "$ROOT/tools" || exit 9
run c6 timeout 590 uv run -q --with tokenizers==0.22.2 python long_decode.py --histories ../benchmarks/results/agents/vllm-gap-coding-20261205/histories.json --clients 6 --output 768 --rounds 2 --base "$B"
docker logs -t white-whale-bench 2>&1 | grep -E 'prefix tier=|prefix grid restore=|"event":"kv_restore"|prefill tokens=4|prefix async|discarding' > "$O/restores.log"
free -g > "$O/free-end.txt"
# Session AC addition (after RC1; hold_v.sh's turn-steps-0 greedy was lost to a flip-spec bug): planning greedy,
# 4 tasks, with the harness pins of this boot (turn steps 0): G-0 digest 2bb91304ddcd = bd69ad3e1899 / f2c88bd52bba /
# 2c10e19dcca4 / 276dd8351570. After every measured read-out above, so it changes none of them.
if [ "${GREEDY:-0}" = 1 ] || [ "$ARM" = RP1 ]; then
    APP=(timeout 900 python3 -I "$ROOT/tools/app_build.py" --base "$B" --log-cmd "docker logs -t --since {since} white-whale-bench")
    for h in g1:plan-configurator-state,plan-fastapi-review g2:plan-rust-async,plan-dashboard-spec; do
        n=${h%%:*}; t=${h#*:}
        run "gz-$n" "${APP[@]}" --tasks "$t" --history 40000 --transcripts "$O/transcripts-gz-$n"
        log "gz-$n $(python3 -I "$S/summ.py" "$O" "gz-$n")"
    done
fi
docker logs white-whale-bench 2>&1 | gzip > "$O/server.log.gz"
docker logs white-whale-bench 2>&1 | grep -n -i -E 'panic|fatal|illegal|CUDA error|terminating worker|Warp MMU|timeout' | head -20 > "$O/fatal-grep.txt"
log "fatal-grep lines: $(wc -l < "$O/fatal-grep.txt"); xid=$(xid)"
touch "$O/ALL-DONE"
release "all runs done" 0
