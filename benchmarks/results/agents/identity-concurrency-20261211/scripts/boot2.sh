#!/bin/bash
# boot.sh LABEL IMAGE GRID RUN...   RUN = c1|c2|c3 (planning set, greedy, --clients N), on one cold boot, fresh private tier.
L=$1; IMG=$2; GRID=$3; shift 3; RUNS="$*"
R=/home/theo/llm/white-whale/benchmarks/results/agents/identity-concurrency-20261211
export WW_IMAGE=$IMG WW_BENCH_OUT=$R/$L
cd /home/theo/llm/white-whale
source benchmarks/harness/lib.sh
D=$OUT
note() { echo "$(date -Is) $*" | tee -a "$D/runner.log"; }
xid() { journalctl -k --no-pager | grep -c 'NVRM: Xid'; }
on_exit() { local rc=$?; trap - EXIT
  docker ps -aq -f "name=^$SERVICE\$" | grep -q . && { docker logs -t "$SERVICE" 2>&1 | gzip > $D/server.log.gz; server_down; }
  rm -rf "$D/prefix-scratch"; note "restoring production"; restore_production; production_running || note "RESTORE FAILED"
  note "end rc=$rc xid=$(xid) disk=$(df -h /home | awk 'NR==2{print $4}')"; echo $rc > $D/DONE; }
trap on_exit EXIT
exec 9>>/tmp/ds4-gpu-job.lock; flock -w 60 9 || { note "GPU lock held"; exit 2; }
avail=$(df -BG /home | awk 'NR==2{gsub("G","",$4); print $4}'); [ "$avail" -ge 80 ] || { note "ABORT disk ${avail}G"; exit 5; }
note "start image=$IMG grid=$GRID extra=${EXTRA:-} runs=$RUNS xid=$(xid) disk=${avail}G"
stop_production
server_up WW_PREFIX_GRID=$GRID WW_STEP_TIMING=1 ${EXTRA:-} || { note "boot failed"; exit 3; }
docker exec "$SERVICE" env | grep -E '^CUDA_|^WW_' | sort > "$D/env"
docker logs "$SERVICE" 2>&1 | grep -m1 'prefix grid' > $D/grid_line
metrics() { curl -s -m 10 ${API_KEY:+-H "Authorization: Bearer $API_KEY"} "$BASE/metrics"; }
for run in $RUNS; do
  cl=${run#c}
  metrics > $D/$run.m0.json; since=$(date -u +%Y-%m-%dT%H:%M:%SZ); t0=$(date +%s)
  python3 -I tools/app_build.py --base "$BASE" --tasks planning --clients $cl --transcripts $D/$run-tr \
    --log-cmd "docker logs -t --since {since} $SERVICE" > $D/$run.jsonl 2> $D/$run.err
  note "$run rc=$? s=$(( $(date +%s) - t0 )) xid=$(xid)"
  metrics > $D/$run.m1.json
  docker logs -t --since $since $SERVICE 2>&1 | gzip > $D/$run.engine.log.gz
done
exit 0
