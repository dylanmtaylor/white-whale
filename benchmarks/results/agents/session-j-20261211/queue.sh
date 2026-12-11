#!/bin/bash
# queue.sh <name> "<args>" ["<args>"...]: run turn_ttft.sh steps one after another (each < 10 min); stop at a FAULT
# or a non-zero exit. Special arg "QMT <boot>" runs the multi-turn GSM8K probe on the held engine.
O=/home/theo/llm/white-whale/benchmarks/results/agents/session-j-20261211
cd /home/theo/llm/white-whale
export WW_IMAGE=white-whale:a56ac98 WW_BENCH_OUT=$O STOP_PRODUCTION=1
name=$1; shift
i=0
for a in "$@"; do
    i=$((i + 1))
    [ -e "$O/FAULT" ] && { echo "$(date -Is) FAULT present, stop"; exit 1; }
    echo "$(date -Is) start: $a"
    if [[ $a == QMTC* ]]; then
        b=${a#QMTC }; t0=$(date -Is)
        timeout 580 python3 -I benchmarks/harness/quality_multiturn.py --out "$O/$b/qmtc.jsonl" --n 6 --conc 1 --vary-exemplars > "$O/$b/qmtc.out" 2>&1
        rc=$?; docker logs -t --since "$t0" white-whale-bench 2>&1 | gzip > "$O/$b/qmtc.engine.log.gz"
    elif [[ $a == QMT* ]]; then
        b=${a#QMT }; t0=$(date -Is)
        timeout 580 python3 -I benchmarks/harness/quality_multiturn.py --out "$O/$b/qmt.jsonl" --n 200 --conc 4 > "$O/$b/qmt.out" 2>&1
        rc=$?; docker logs -t --since "$t0" white-whale-bench 2>&1 | gzip > "$O/$b/qmt.engine.log.gz"
    else
        # shellcheck disable=SC2086
        env -u SHELLOPTS bash benchmarks/harness/turn_ttft.sh $a > "$O/steps/$name-$i-$(echo "$a" | cut -c1-60 | tr ' =/' '_-_').log" 2>&1
        rc=$?
    fi
    echo "$(date -Is) done rc=$rc: $a"
    [ $rc = 0 ] || exit $rc
done
echo "$(date -Is) QUEUE DONE"
