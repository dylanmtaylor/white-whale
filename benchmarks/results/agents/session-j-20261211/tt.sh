#!/bin/bash
# Session J step launcher: tt.sh <logname> NAME=VAL... -> nohup turn_ttft.sh in the background, pid in <log>.pid
cd /home/theo/llm/white-whale
export WW_IMAGE=white-whale:a56ac98 WW_BENCH_OUT=/home/theo/llm/white-whale/benchmarks/results/agents/session-j-20261211 STOP_PRODUCTION=1
log=$WW_BENCH_OUT/steps/$1.log; shift; mkdir -p "$WW_BENCH_OUT/steps"
nohup env -u SHELLOPTS bash benchmarks/harness/turn_ttft.sh "$@" > "$log" 2>&1 < /dev/null &
echo $! > "$log.pid"; echo "pid $! -> $log"
