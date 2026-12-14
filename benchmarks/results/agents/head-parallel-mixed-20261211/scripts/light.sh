#!/bin/bash
# light.sh LABEL ENV...: cold boot (fresh tier, no prime): planning C1 (client 0), --solo-client 1, --solo-client 2,
# solo tails (tail_decode --decoders 0) for both fixture seeds. Production restored by the EXIT trap.
L=$1; shift
W=/home/theo/llm/white-whale; R=$W/benchmarks/results/agents/head-parallel-mixed-20261211; O=$R/$L; S=$R/scripts
mkdir -p $O
export WW_IMAGE=white-whale:28ff1bc WW_BENCH_OUT=$O
source $W/benchmarks/harness/lib.sh
xid() { journalctl -k --no-pager | grep -c 'NVRM: Xid'; }
note() { echo "$(date -Is) $*" | tee -a $O/run.log; }
X0=$(xid)
on_exit() { local rc=$?; trap - EXIT
  docker ps -aq -f "name=^white-whale-bench\$" | grep -q . && { docker logs -t white-whale-bench 2>&1 | gzip > $O/server.log.gz; server_down; }
  rm -rf $O/prefix-scratch; note "restoring production"; restore_production; production_running && note "production up" || note "RESTORE FAILED"
  note "end rc=$rc xid=$(xid) disk=$(df -h /home | awk 'NR==2{print $4}')"; echo $rc > $O/DONE; }
trap on_exit EXIT
exec 9>>/tmp/ds4-gpu-job.lock; flock -w 60 9 || { note "GPU lock held"; exit 2; }
avail=$(df -BG /home | awk 'NR==2{gsub("G","",$4); print $4}'); [ "$avail" -ge 80 ] || { note "ABORT disk ${avail}G"; exit 5; }
note "start label=$L env='$*' xid=$X0 disk=${avail}G"
server_up WW_STEP_TIMING=1 "$@" || { note "boot failed"; exit 3; }
docker exec white-whale-bench env | grep -E '^WW_|^CUDA_' | sort > $O/env
note "env: $(grep -E '^WW_HEAD_PARALLEL|^WW_TP2_ASYNC_PEER|^WW_PROMPT_ORDER' $O/env | tr '\n' ' ')"
metrics() { curl -s -m 10 -H "Authorization: Bearer $API_KEY" "$BASE/metrics"; }
check() { local x; x=$(xid); docker logs --since "$1" white-whale-bench 2>&1 | grep -iE 'panic|error 700|illegal|CUDA error|Xid|FATAL' | head -5 > $O/$2.fatal
  note "$2 rc=$3 s=$(( $(date +%s) - $4 )) xid=$x fatal_lines=$(wc -l < $O/$2.fatal)"
  [ "$x" = "$X0" ] || { note "XID CHANGED $X0 -> $x: stopping"; exit 9; }
  docker ps -q -f "name=^white-whale-bench\$" | grep -q . || { note "engine died"; exit 8; }; }
app() { local n=$1; shift; metrics > $O/$n.m0.json; local since=$(date -u +%Y-%m-%dT%H:%M:%SZ) t0=$(date +%s)
  python3 -I $W/tools/app_build.py --base "$BASE" --tasks planning "$@" --transcripts $O/$n-tr \
    --log-cmd "docker logs -t --since {since} white-whale-bench" > $O/$n.jsonl 2> $O/$n.err; local rc=$?
  metrics > $O/$n.m1.json; docker logs -t --since $since white-whale-bench 2>&1 | gzip > $O/$n.engine.log.gz; check $since $n $rc $t0; }
tails() { local n=$1; shift; local since=$(date -u +%Y-%m-%dT%H:%M:%SZ) t0=$(date +%s)
  python3 -I $S/tail_decode.py --base "$BASE" --decoders 0 --warmup 0 --gap 0.5 "$@" > $O/$n.jsonl 2> $O/$n.err; check $since $n $? $t0; }
app c1 --clients 1
app s1 --clients 1 --solo-client 1
app s2 --clients 1 --solo-client 2
tails ts1 --seed 20261211
tails ts2 --seed 20261311
exit 0
