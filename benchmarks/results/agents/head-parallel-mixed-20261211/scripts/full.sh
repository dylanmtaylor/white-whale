#!/bin/bash
# full.sh LABEL "BOOT_ENV": one cold boot (fresh tier) = warm_bracket C C (PRIME=cold, c6/c1/25k/needle: r82 digests,
# two samples), then on the held engine: planning C3 fresh, tail_decode x2 (fresh prompts during 6-client decode),
# agent_tail.sh (SERVER=external), planning C2 (history seed 20261309, fresh). Production restored by the EXIT trap.
L=$1; BE=$2
W=/home/theo/llm/white-whale; R=$W/benchmarks/results/agents/head-parallel-mixed-20261211; O=$R/$L; S=$R/scripts
mkdir -p $O
export WW_BENCH_OUT=$O/hold
source $W/benchmarks/harness/lib.sh
xid() { journalctl -k --no-pager | grep -c 'NVRM: Xid'; }
note() { echo "$(date -Is) $*" | tee -a $O/run.log; }
X0=$(xid)
on_exit() { local rc=$?; trap - EXIT
  touch $O/wb/RELEASE 2>/dev/null; [ -n "${WB:-}" ] && wait $WB 2>/dev/null; note "warm_bracket exit"
  docker ps -aq -f "name=^white-whale-bench\$" | grep -q . && { docker logs -t white-whale-bench 2>&1 | gzip > $O/server-tail.log.gz; server_down; }
  rm -rf $O/wb/prefix-scratch $O/hold/prefix-scratch $O/at/prefix-scratch
  note "restoring production"; restore_production; production_running && note "production up" || note "RESTORE FAILED"
  note "end rc=$rc xid=$(xid) disk=$(df -h /home | awk 'NR==2{print $4}')"; echo $rc > $O/DONE; }
trap on_exit EXIT
avail=$(df -BG /home | awk 'NR==2{gsub("G","",$4); print $4}'); [ "$avail" -ge 80 ] || { note "ABORT disk ${avail}G"; exit 5; }
note "start label=$L boot_env='$BE' xid=$X0 disk=${avail}G"
load_key || exit 2
( cd $W && WW_IMAGE=white-whale:28ff1bc WW_BENCH_OUT=$O/wb PRIME=cold PHASES=c6,c1,25k,needle HOLD=1 STOP_PRODUCTION=1 \
  NO_RESTORE=1 BOOT_ENV="$BE" env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh C C > $O/wb.out 2>&1 ) &
WB=$!
while [ ! -e $O/wb/HOLDING ]; do kill -0 $WB 2>/dev/null || { note "warm_bracket ended without holding"; exit 3; }; sleep 10; done
note "holding; xid=$(xid)"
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
tails() { local n=$1; shift; metrics > $O/$n.m0.json; local since=$(date -u +%Y-%m-%dT%H:%M:%SZ) t0=$(date +%s)
  python3 -I $S/tail_decode.py --base "$BASE" "$@" > $O/$n.jsonl 2> $O/$n.err; local rc=$?
  metrics > $O/$n.m1.json; docker logs -t --since $since white-whale-bench 2>&1 | gzip > $O/$n.engine.log.gz; check $since $n $rc $t0; }
app c3 --clients 3
tails td1 --seed 20261211
tails td2 --seed 20261311
since=$(date -u +%Y-%m-%dT%H:%M:%SZ); t0=$(date +%s)
( cd $W && SERVER=external SEED=777001 WW_BENCH_OUT=$O/at env -u SHELLOPTS bash benchmarks/harness/agent_tail.sh at > $O/at.out 2>&1 ); check $since at $? $t0
app c2 --clients 2 --history-seed 20261309
metrics > $O/final.m.json
exit 0
