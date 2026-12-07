#!/bin/bash
# r74 Job 3 (2026-12-07): alloc trace boot. Production image + production.env + DS4_ALLOC_TRACE=1
# DS4_MEMINFO_CACHE_VERIFY=1, cuBLAS API log to stderr (CUBLAS_LOGINFO_DBG) to time cuBLAS calls against the
# meminfo overestimate line; boot (incl. its warm-up decode) + one 25k C6 wave. Extra ENV=VAL args are passed through
# (e.g. label=J3b CUBLAS_WORKSPACE_CONFIG=:4096:2 for the workspace-size control). Restores production at the end.
set -u
REPO=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine
O=$REPO/benchmarks/results/agents/r74-20261207
export DS4_BENCH_OUT=$O DS4_IMAGE=ds4-flash-rs:tp2-r73-20261207
label=J3; ws=; args=()
for a in "$@"; do case $a in label=*) label=${a#label=};; CUBLAS_WORKSPACE_CONFIG=*) ws=${a#*=};; *) args+=("$a");; esac; done
{ echo "services:"; echo "  dsv41-flash-exl3:"; echo "    environment:"
  echo '      CUBLAS_LOGINFO_DBG: "1"'; echo '      CUBLAS_LOGDEST_DBG: "stderr"'
  [ -n "$ws" ] && echo "      CUBLAS_WORKSPACE_CONFIG: \"$ws\""; } > "$O/$label.compose.yml"
export DS4_EXTRA_COMPOSE="-f $O/$label.compose.yml"
source $REPO/benchmarks/harness/lib.sh
trap 'restore_production' EXIT
xb=$(xid_count); echo "start $(date -Is) label=$label image=$DS4_IMAGE ws=$ws args=${args[*]} xid_before=$xb" > "$O/$label.meta"
load_key || exit 1
if server_up DS4_ALLOC_TRACE=1 DS4_MEMINFO_CACHE_VERIFY=1 DS4_MOE_STATS=0 "${args[@]}"; then
    echo "serving $(date -Is)" >> "$O/$label.meta"
    docker exec $SERVICE env | grep -E '^CUDA_|^DS4_|^CUBLAS' | sort > "$O/$label.env"
    curl -s -m 10 -H "Authorization: Bearer $API_KEY" http://127.0.0.1:8001/metrics > "$O/$label.metrics-boot.json"
    DS4_GPUS=1,2 SERVER=external CLIENTS=6 WAVES=1 VARY=7 env -u SHELLOPTS bash $REPO/benchmarks/harness/decode.sh "$label-c6-25k" \
        > "$O/$label-c6-25k.summary" 2>&1; echo "c6_rc=$? $(date -Is)" >> "$O/$label.meta"
    sleep 21   # let the 20 s alloc-trace histogram flush once more
    curl -s -m 10 -H "Authorization: Bearer $API_KEY" http://127.0.0.1:8001/metrics > "$O/$label.metrics-final.json"
    docker logs -t $SERVICE > "$O/$label.server.log" 2>&1; server_down
else echo "server_up failed" >> "$O/$label.meta"; docker logs -t $SERVICE > "$O/$label.server.log" 2>&1; server_down; fi
restore_production; trap - EXIT
echo "xid_after=$(xid_count) fatal=$(grep -c -E 'error 700|illegal memory|Warp MMU|engine marked unavailable' "$O/$label.server.log") end $(date -Is)" >> "$O/$label.meta"
gzip -f "$O/$label.server.log"; touch "$O/DONE-$label"
