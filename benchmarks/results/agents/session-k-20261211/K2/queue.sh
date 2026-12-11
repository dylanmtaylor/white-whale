#!/bin/bash
# queue.sh <name> "<args>" ["<args>"...]: run turn_ttft.sh steps one after another (each < 10 min, STEP_TIMEOUT=600);
# stop at a FAULT or a non-zero exit (session J pattern).
O=/home/theo/llm/white-whale/benchmarks/results/agents/session-k-20261211/K2
cd /home/theo/llm/white-whale
export WW_IMAGE=white-whale:a56ac98 WW_BENCH_OUT=$O STOP_PRODUCTION=1 HOLD_MAX_S=10800 STEP_TIMEOUT=600
[ -z "$(pgrep -x cargo)" ] || { echo "$(date -Is) cargo running, stop"; exit 2; }
name=$1; shift
i=0
for a in "$@"; do
    i=$((i + 1))
    [ -e "$O/FAULT" ] && { echo "$(date -Is) FAULT present, stop"; exit 1; }
    echo "$(date -Is) start: $a"
    # shellcheck disable=SC2086
    env -u SHELLOPTS bash benchmarks/harness/turn_ttft.sh $a > "$O/steps/$name-$i-$(echo "$a" | cut -c1-60 | tr ' =/:+' '_-___').log" 2>&1
    rc=$?
    echo "$(date -Is) done rc=$rc: $a"
    [ $rc = 0 ] || exit $rc
done
echo "$(date -Is) QUEUE DONE"
