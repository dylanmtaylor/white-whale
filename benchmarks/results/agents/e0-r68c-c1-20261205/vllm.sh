#!/bin/bash
# vllm.sh <label>   vLLM recipe (model-cli's ~/llm/models/dsv41-flash-exl3.yml) + a fresh isolated LMCache dir
# (vllm-lmcache-fresh.yml), as in vllm-gap-coding-20261205. Stops production and any harness server first,
# boots, sends one warm-up request, then on the same boot:
#   c6     long_decode --external --clients 6 --rounds 2 (wave 0 is the cold prime: vLLM prefills the six 404k
#          prompts serially; waves 1-2 are the fresh C6 404k reference)
#   c1     long_decode --external --clients 1 --rounds 2 (warm-up + 2 measured waves, C1 404k)
#   25k    edit_scaling --clients 1 --waves 2 --vary 7 (25k C1 reference: warm-up + 1 measured wave)
# Sample counts follow the 2-sample time budget set 2026-12-05 23:00.
# Prometheus spec-decode / prefix counters before and after each phase. Stops vLLM with model-cli stop.
REPO=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine
export DS4_BENCH_OUT=$REPO/benchmarks/results/agents/e0-r68c-c1-20261205
label=$1
source $REPO/benchmarks/harness/lib.sh
O=$DS4_BENCH_OUT; HIST=$REPO/benchmarks/results/agents/vllm-gap-coding-20261205/histories.json
rm -f "$O/DONE-$label" "$O/FAULT-$label"
xb=$(xid_count)
load_key
uvpy() { (cd $REPO/tools && uv run -q --with tokenizers==0.22.2 python "$@"); }
prom() { curl -s -m 20 -H "Authorization: Bearer $API_KEY" http://127.0.0.1:8001/metrics \
    | grep -E '^vllm:(spec_decode|prefix_cache|external_prefix|prompt_tokens|num_preemptions|generation_tokens|request_success|iteration_tokens|time_per_output|inter_token)' | grep -v _created > "$O/$label.$1.prom"; }
{
echo "start $(date -Is) vllm boot: docker compose -f ~/llm/models/dsv41-flash-exl3.yml -f vllm-lmcache-fresh.yml up -d"
echo "xid_before=$xb"
nvidia-smi --query-gpu=index,power.limit --format=csv,noheader
} > "$O/$label.meta"
docker stop -t 240 dsv41-flash-rust >/dev/null 2>&1; docker rm dsv41-flash-rust >/dev/null 2>&1
server_down
vram_sampler "$O/$label.vram" & vs=$!
rc=0
docker compose -f ~/llm/models/dsv41-flash-exl3.yml -f $O/vllm-lmcache-fresh.yml up -d >> "$O/$label.meta" 2>&1 || rc=1
t0=$(date +%s); up=0
for i in $(seq 1 240); do
    curl -sf -m 5 -H "Authorization: Bearer $API_KEY" http://127.0.0.1:8001/v1/models >/dev/null && { up=1; break; }
    docker ps -q -f name=dsv41-flash-exl3 | grep -q . || break
    sleep 5
done
echo "serving=$up after $(( $(date +%s) - t0 )) s $(date -Is)" >> "$O/$label.meta"
docker exec dsv41-flash-exl3 env | grep -E 'DSV41_LMCACHE_DIR|CUDA_VISIBLE' >> "$O/$label.meta"
if [ $up = 1 ] && [ $rc = 0 ]; then
    curl -s -m 600 -H "Authorization: Bearer $API_KEY" -H 'Content-Type: application/json' http://127.0.0.1:8001/v1/chat/completions \
        -d '{"model":"DeepSeek V4.1 Flash","max_tokens":64,"temperature":0,"messages":[{"role":"user","content":"Write a Python function that reverses a string."}]}' \
        > "$O/$label.warmup.json"; echo "warmup $(date -Is)" >> "$O/$label.meta"
    for ph in "c6 6 2" "c1 1 2"; do
        set -- $ph
        prom $1-before
        uvpy long_decode.py --external --chunk-size 64 --histories "$HIST" --clients $2 --output 768 --rounds $3 \
            > "$O/$label-$1.jsonl" 2> "$O/$label-$1.err" || { rc=$?; echo "$1 rc=$rc" >> "$O/$label.meta"; }
        prom $1-after; echo "phase_$1 rc=$rc $(date -Is)" >> "$O/$label.meta"
        [ $rc = 0 ] || break
    done
    if [ $rc = 0 ]; then
        prom 25k-before
        python3 $REPO/tools/edit_scaling.py --clients 1 --waves 2 --vary 7 > "$O/$label-25k-c1.jsonl" 2> "$O/$label-25k.err" || rc=$?
        prom 25k-after; echo "phase_25k rc=$rc $(date -Is)" >> "$O/$label.meta"
    fi
else rc=1; fi
docker logs -t dsv41-flash-exl3 > "$O/$label.server.log" 2>&1
env -u SHELLOPTS model-cli stop >> "$O/$label.meta" 2>&1
docker ps --format '{{.Names}}' | grep -q '^dsv41-flash-exl3$' && docker compose -f ~/llm/models/dsv41-flash-exl3.yml down --timeout 240 >/dev/null 2>&1
kill $vs 2>/dev/null
xa=$(xid_count)
{ echo "xid_after=$xa"; echo "rc=$rc end $(date -Is)"; } >> "$O/$label.meta"
gzip -f "$O/$label.server.log"
{ [ "$xa" != "$xb" ] || [ "$rc" != 0 ]; } && touch "$O/FAULT-$label"
echo $rc > "$O/DONE-$label"
