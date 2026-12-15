#!/bin/bash
# Step 1: stop the vLLM 1214 stack gracefully (its cache stays), wait until GPUs 1 and 2 have no compute apps.
S=$(cd "$(dirname "$0")" && pwd)
log() { echo "$(date -Is) $*" | tee -a "$S/run.log"; }
log "vLLM before: $(docker ps --format '{{.Names}} {{.Image}} {{.Status}}' | grep dsv41-flash-exl3)"
cd ~/src/deepseek-flash-v4.1-dual-rtx-6000/compose || exit 2
t0=$(date +%s)
docker compose down > "$S/stop_vllm.compose.log" 2>&1; rc=$?
log "docker compose down rc=$rc in $(( $(date +%s) - t0 )) s"
for i in $(seq 1 60); do
    n=$(nvidia-smi --query-compute-apps=gpu_bus_id,pid --format=csv,noheader -i 1,2 2>/dev/null | grep -c .)
    [ "$n" = 0 ] && { log "GPUs 1,2: no compute apps after $(( $(date +%s) - t0 )) s"; break; }
    sleep 5
done
nvidia-smi --query-gpu=index,name,memory.used --format=csv | tee -a "$S/run.log"
docker ps -a --format '{{.Names}} {{.Status}}' | grep -i dsv41 | tee -a "$S/run.log"
[ "$n" = 0 ]
