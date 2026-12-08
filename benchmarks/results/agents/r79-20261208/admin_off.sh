#!/bin/bash
# r79 (B): one short boot of the r79 candidate with DS4_ADMIN_FLAGS=0 (production.env of /tmp/ds4-r79 otherwise):
# boot line, GET/POST /admin/flags and /admin/flags/reset must answer 404, /metrics runtime_flags_enabled false and
# generation 0, one chat request served (17*23), Xid unchanged. No bracket. Production is restored by the caller.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r79-20261208
export DS4_BENCH_OUT=$O DS4_IMAGE=ds4-flash-rs:tp2-r79-cand-20261208
source /tmp/ds4-r79/benchmarks/harness/lib.sh
L=$O/AOFF.txt; xb=$(xid_count)
{ echo "start $(date -Is) image=$DS4_IMAGE id=$(docker image inspect $DS4_IMAGE --format '{{.Id}}') xid_before=$xb"
if server_up DS4_ADMIN_FLAGS=0; then
    echo "serving $(date -Is)"
    docker exec $SERVICE env | grep -E '^DS4_ADMIN_FLAGS'
    docker logs $SERVICE 2>&1 | grep -E 'runtime flags' | head -3
    load_key
    for m in "GET /admin/flags" "POST /admin/flags" "POST /admin/flags/reset"; do
        set -- $m
        b=(); [ $1 = POST ] && b=(-H 'Content-Type: application/json' -d '{"set": {"DS4_SPLIT_ARGMAX": "0"}}')
        echo "$m -> $(curl -s -o /dev/null -w '%{http_code}' -m 10 -X $1 -H "Authorization: Bearer $API_KEY" "${b[@]}" http://127.0.0.1:8001$2)"
    done
    curl -s -m 10 -H "Authorization: Bearer $API_KEY" http://127.0.0.1:8001/metrics | python3 -c 'import json,sys; m=json.load(sys.stdin); print("metrics runtime_flags_enabled", m.get("runtime_flags_enabled"), "generation", m.get("runtime_flags_generation"), "split_argmax", (m.get("runtime_flags") or {}).get("flags", {}).get("DS4_SPLIT_ARGMAX"))'
    curl -s -m 300 http://127.0.0.1:8001/v1/chat/completions -H "Authorization: Bearer $API_KEY" -H 'Content-Type: application/json' \
        -d '{"model":"DeepSeek V4.1 Flash","messages":[{"role":"user","content":"What is 17*23? Reply with the number only."}],"max_tokens":200,"temperature":0}' \
        | python3 -c 'import json,sys; d=json.load(sys.stdin); print("chat:", d["choices"][0]["message"]["content"], d["choices"][0]["finish_reason"])'
    docker logs -t $SERVICE > $O/AOFF.server.log 2>&1; gzip -f $O/AOFF.server.log
    server_down
else echo "server_up failed"; docker logs -t $SERVICE > $O/AOFF.server.log 2>&1; gzip -f $O/AOFF.server.log; server_down; fi
echo "xid_after=$(xid_count) end $(date -Is)"; } > $L 2>&1
