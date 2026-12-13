#!/bin/bash
# Session W, one burst arm on a held cold boot (emptied private tier, PRIME=none). Per plan section 2:
# warm-up, prime (six cold 404k, seed 26611502719397, 128 tokens), C6 coding burst (long_decode --rounds 2: wave 0 =
# the cold 768-token burst, wave 1 = the first warm wave, wave 2), log lines, agents probe (PROBE=1).
# NREF=1 (an rr arm): afterwards WW_PREFIX_SHARE=0 and the four B1 preambles, the cold reference for the followers.
D=$1; ARM=$2; O=$D/runs; mkdir -p "$O"
. "$(dirname "$0")/common.sh"
wait_hold; xid_check "at hold start"
log "holding $ARM; /home free $(df -h --output=avail /home | tail -1)"
curl -s -m 30 "${H[@]}" "$B/admin/flags" > "$O/flags-boot.json"
warmup
cd "$ROOT/tools" || exit 9
run prime timeout 590 uv run -q --with tokenizers==0.22.2 python six_streams.py --seed 26611502719397 --input 404000 --output 128 --rounds 1 --base "$B"
run c6 timeout 590 uv run -q --with tokenizers==0.22.2 python long_decode.py --histories ../benchmarks/results/agents/vllm-gap-coding-20261205/histories.json --clients 6 --output 768 --rounds 2 --base "$B"
docker logs white-whale-bench 2>&1 | grep -E 'prefix tier=|prompt_order|prefix share|kept out|evict' > "$O/tier-lines.txt"
if [ "${PROBE:-0}" = 1 ]; then
    for s in 730001 730011; do
        run "probe-$s" timeout 590 python3 -I "$ROOT/benchmarks/results/agents/r82-20261208/agents_probe.py" --seed $s --base "$B"
    done
fi
if [ -n "${B2:-}" ]; then
    # B2 (plan section 4): one cold ~400k prompt, 2 s later six fresh edits (preamble B2_PRE) under arrival order.
    if [ "$ARM" = X2b ]; then
        # The candidate pair (FCFS + burst eviction) with the B1 candidate: step extents, a standalone fresh fan-out.
        flip b2-step "S:WW_PREFIX_SHARE_EXTENT=step"
        run b2-solo-step python3 -I "$S/edit_salted.py" --preamble "Here is one Python module:" --clients 6 --waves 1 --base "$B"
    fi
    metrics > "$O/metrics-b2-before.json"
    (cd "$ROOT/tools" && uv run -q --with tokenizers==0.22.2 python cold_prefill.py --base "$B" "127000,$B2") > "$O/b2-long.jsonl" 2> "$O/b2-long.err" &
    lp=$!
    sleep 2
    run b2-edits python3 -I "$S/edit_salted.py" --preamble "$B2_PRE" --clients 6 --waves 1 --base "$B"
    wait $lp; log "b2 long rc=$?"
    metrics > "$O/metrics-b2-after.json"
    [ "$ARM" = X2b ] && flip b2-end C
fi
if [ "${NREF:-0}" = 1 ]; then
    flip nref "N:WW_PREFIX_SHARE=0"
    i=0
    for p in "Here is a Python file:" "Below is a Python module:" "This is a Python module:" "Here is the Python module:"; do
        i=$((i + 1))
        run "nref-$i" python3 -I "$S/edit_salted.py" --preamble "$p" --clients 6 --waves 1 --base "$B"
    done
    flip nref-end C
fi
docker logs white-whale-bench 2>&1 | gzip > "$O/server.log.gz"
docker logs white-whale-bench 2>&1 | grep -n -i -E 'panic|fatal|illegal|CUDA error|terminating worker|Warp MMU|timeout' | head -20 > "$O/fatal-grep.txt"
log "fatal-grep lines: $(wc -l < "$O/fatal-grep.txt"); xid=$(xid)"
touch "$O/ALL-DONE"
release "all runs done" 0
