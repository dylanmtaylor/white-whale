#!/bin/bash
# queue.sh <name> "<args>" ...: session P runner (session N's p2/queue.sh): turn_ttft.sh steps in order (each < 10 min,
# STEP_TIMEOUT=590), stop at FAULT / non-zero exit / Xid change. Special args: "QMT <boot>" multi-turn GSM8K (200 q,
# conc 4); "QMT2 <boot>" chained GSM8K (--chain 4 --n 200 --exemplars 8 --conc 4).
O=/home/theo/llm/white-whale/benchmarks/results/agents/session-p-20261212
cd /home/theo/llm/white-whale || exit 2
export WW_IMAGE=${WW_IMAGE:?} WW_BENCH_OUT=$O STOP_PRODUCTION=1 HOLD_MAX_S=14400 STEP_TIMEOUT=590
source benchmarks/harness/lib.sh; load_key >/dev/null 2>&1
name=$1; shift
i=0
for a in "$@"; do
    i=$((i + 1))
    [ -e "$O/FAULT" ] && { echo "$(date -Is) FAULT present, stop"; exit 1; }
    x0=$(xid_count)
    echo "$(date -Is) start: $a (Xid $x0)"
    if [[ $a == QMT2* || $a == QMT* ]]; then
        if [[ $a == QMT2* ]]; then b=${a#QMT2 }; f=qmt2; extra=(--chain 4 --n 200 --exemplars 8 --conc 4)
        else b=${a#QMT }; f=qmt; extra=(--n 200 --conc 4); fi
        t0=$(date -Is)
        curl -s -m 20 -H "Authorization: Bearer $API_KEY" "$BASE/metrics" > "$O/$b/$f.metrics-before.json"
        timeout 580 python3 -I benchmarks/harness/quality_multiturn.py --out "$O/$b/$f.jsonl" "${extra[@]}" > "$O/$b/$f.out" 2>&1
        rc=$?; docker logs -t --since "$t0" white-whale-bench 2>&1 | gzip > "$O/$b/$f.engine.log.gz"
        curl -s -m 20 -H "Authorization: Bearer $API_KEY" "$BASE/metrics" > "$O/$b/$f.metrics-after.json"
    else
        # shellcheck disable=SC2086
        env -u SHELLOPTS bash benchmarks/harness/turn_ttft.sh $a > "$O/steps/$name-$i-$(echo "$a" | cut -c1-60 | tr ' =/,' '_-__').log" 2>&1
        rc=$?
    fi
    x1=$(xid_count)
    echo "$(date -Is) done rc=$rc: $a (Xid $x1)"
    [ "$x0" = "$x1" ] || { echo "$(date -Is) Xid $x0 -> $x1: stop"; touch "$O/FAULT"; exit 3; }
    [ $rc = 0 ] || exit $rc
done
echo "$(date -Is) QUEUE DONE"
