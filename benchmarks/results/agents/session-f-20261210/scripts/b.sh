#!/bin/bash
# Session F B: idle-cap arm. Two cold boots of WW_IMAGE (grid on, fresh private tier each):
#   B65 = WW_IDLE_TOOL_PREFILL_MAX_TOKENS=65536, B32 = 32768 (production). Each: app_build default C1 first pass, then --clients 2.
R=/home/theo/llm/white-whale/benchmarks/results/agents/session-f-20261210
export WW_IMAGE=${WW_IMAGE:-white-whale:28ff1bc} WW_BENCH_OUT=$R/b
ARMS=${ARMS:-B65 B32}
cd /home/theo/llm/white-whale
source benchmarks/harness/lib.sh
note() { echo "$(date -Is) $*" | tee -a "$OUT/runner.log"; }
xid() { journalctl -k --no-pager | grep -c 'NVRM: Xid'; }
on_exit() {
  local rc=$?; trap - EXIT
  docker ps -aq -f "name=^$SERVICE\$" | grep -q . && server_down
  rm -rf "$OUT/prefix-scratch"
  if [ "${NO_RESTORE:-0}" != 1 ]; then note "restoring production"; restore_production; production_running || note "RESTORE FAILED"; fi
  note "end rc=$rc xid=$(xid) disk=$(df -h /home | awk 'NR==2{print $4}')"; echo $rc > "$OUT/DONE"
}
trap on_exit EXIT
exec 9>>/tmp/ds4-gpu-job.lock; flock -n 9 || { note "GPU lock held"; exit 2; }
note "start image=$WW_IMAGE xid=$(xid) disk=$(df -h /home | awk 'NR==2{print $4}')"
stop_production
metrics() { curl -s -m 10 ${API_KEY:+-H "Authorization: Bearer $API_KEY"} "$BASE/metrics"; }
for a in $ARMS; do
  cap=${a#B}; cap=$([ "$cap" = 65 ] && echo 65536 || echo 32768)
  d=$OUT/$a; mkdir -p $d
  avail=$(df -BG /home | awk 'NR==2{gsub("G","",$4); print $4}'); [ "$avail" -ge 80 ] || { note "ABORT disk ${avail}G"; exit 5; }
  xb=$(xid); note "$a: boot cap=$cap xid=$xb"
  server_up WW_PREFIX_GRID=1 WW_IDLE_TOOL_PREFILL_MAX_TOKENS=$cap || { note "$a boot failed"; docker logs -t $SERVICE > $d/server.log 2>&1; exit 3; }
  docker exec "$SERVICE" env | grep -E '^CUDA_|^WW_' | sort > "$d/env"
  docker logs "$SERVICE" 2>&1 | grep -m1 '^prefix grid: ' > $d/grid_line
  for run in c1 c2; do
    cl=1; [ $run = c2 ] && cl=2
    metrics > $d/$run.m0.json; t0=$(date +%s)
    python3 -I tools/app_build.py --base "$BASE" --clients $cl --idle-cap $cap --transcripts $d/$run-tr \
      --log-cmd "docker logs -t --since {since} $SERVICE" > $d/$run.jsonl 2> $d/$run.err
    note "$a $run rc=$? s=$(( $(date +%s) - t0 )) xid=$(xid)"
    metrics > $d/$run.m1.json
  done
  docker logs -t "$SERVICE" > "$d/server.log" 2>&1; gzip -f $d/server.log
  server_down
  [ "$(xid)" = "$xb" ] || { note "$a: STOP Xid $xb -> $(xid)"; exit 4; }
done
exit 0
