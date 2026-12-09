# sourced by boot scripts
E=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine
SVC=${SVC:-dsv41-flash-exl3}
gpu_check() {  # prints engine compute apps per GPU index; fails if any engine pid is on GPU 0
    local pids uu0 apps bad=0
    pids=$(docker top $SVC -eo pid 2>/dev/null | tail -n +2 | tr '\n' ' ')
    uu0=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
    apps=$(nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader)
    echo "engine pids: $pids"
    while IFS=, read -r pid uuid mem; do
        for p in $pids; do [ "$p" = "$pid" ] || continue
            idx=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | grep "${uuid# }" | cut -d, -f1)
            echo "  engine pid $pid on GPU $idx ($mem)"
            [ "${uuid# }" = "$uu0" ] && bad=1
        done
    done <<< "$apps"
    [ $bad = 0 ] && echo "GPU0: no engine process (PASS)" || { echo "GPU0: ENGINE PROCESS FOUND (FAIL)"; return 1; }
}
smoke_engine() { # 1 short request directly on the engine
    curl -s -m 120 -H "Authorization: Bearer $API_KEY" -H 'content-type: application/json' \
      -d '{"model":"x","max_tokens":16,"messages":[{"role":"user","content":"Say OK."}]}' \
      ${WW_BASE:-http://127.0.0.1:8001}/v1/messages | head -c 400; echo
}
