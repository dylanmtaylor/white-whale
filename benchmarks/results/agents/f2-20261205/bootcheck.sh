#!/bin/bash
# bootcheck.sh: F2 arm X boot only (production.env + DS4_RESIDENT_NOWAIT=1 on tp2-r68c), record whether arena v2 is refused, restore production.
REPO=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine
export DS4_BENCH_OUT=$REPO/benchmarks/results/agents/f2-20261205
export DS4_EXTRA_COMPOSE="-f $DS4_BENCH_OUT/core-compose.yml"
export DS4_IMAGE=ds4-flash-rs:tp2-r68c-20261205
source $REPO/benchmarks/harness/lib.sh
O=$DS4_BENCH_OUT; label=X0
xb=$(xid_count)
echo "start $(date -Is) label=$label image=$DS4_IMAGE image_id=$(docker image inspect $DS4_IMAGE --format '{{.Id}}') revision=$(docker image inspect $DS4_IMAGE --format '{{index .Config.Labels "org.opencontainers.image.revision"}}') args=DS4_STEP_TIMING=1 DS4_MOE_STATS=1 DS4_RESIDENT_NOWAIT=1 xid_before=$xb" > $O/$label.meta
rc=0
if server_up DS4_STEP_TIMING=1 DS4_MOE_STATS=1 DS4_RESIDENT_NOWAIT=1; then
  echo "serving $(date -Is)" >> $O/$label.meta
  docker exec $SERVICE env | grep -E '^CUDA_|^DS4_' | sort > $O/$label.env
  load_key; curl -s -m 10 -H "Authorization: Bearer $API_KEY" http://127.0.0.1:8001/metrics > $O/$label.metrics-boot.json
else rc=1; echo "server_up failed" >> $O/$label.meta; fi
docker logs -t $SERVICE > $O/$label.server.log 2>&1
server_down
echo "arena2_refused=$(grep -c 'decode arena v2: DS4_DECODE_ARENA=2 refused' $O/$label.server.log) xid_after=$(xid_count) rc=$rc end $(date -Is)" >> $O/$label.meta
restore_production
echo "restored $(date -Is) prod=$(docker ps --format '{{.Names}} {{.Image}} {{.Status}}' -f name=dsv41-flash-rust)" >> $O/$label.meta
echo $rc > $O/DONE-$label
