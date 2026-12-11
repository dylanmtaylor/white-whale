#!/bin/bash
# queue.sh <name> "<args>" ...: session N phase 2 runner (session L's queue.sh + QMT2 / GB3): run turn_ttft.sh steps in
# order (each < 10 min); stop at FAULT / non-zero exit / Xid change. Special args: "QMT <boot>" multi-turn GSM8K (200 q,
# conc 4); "QMT2 <boot>" chained GSM8K (--chain 4 --n 200 --exemplars 8 --conc 4); "GB3 <boot>" six concurrent planning
# sessions at a 100k history (app_build --clients 6, review gate G-b3); "FLIP <spec>" warm_bracket.py flip.
O=/home/theo/llm/white-whale/benchmarks/results/agents/session-n-20261212/p2
cd /home/theo/llm/white-whale
export WW_IMAGE=${WW_IMAGE:?} WW_BENCH_OUT=$O STOP_PRODUCTION=1
source benchmarks/harness/lib.sh; load_key >/dev/null 2>&1
name=$1; shift
i=0
for a in "$@"; do
    i=$((i + 1))
    [ -e "$O/FAULT" ] && { echo "$(date -Is) FAULT present, stop"; exit 1; }
    x0=$(xid_count)
    echo "$(date -Is) start: $a (Xid $x0)"
    if [[ $a == QMT2* ]]; then
        b=${a#QMT2 }; t0=$(date -Is)
        curl -s -m 20 -H "Authorization: Bearer $API_KEY" "$BASE/metrics" > "$O/$b/qmt2.metrics-before.json"
        timeout 580 python3 -I benchmarks/harness/quality_multiturn.py --out "$O/$b/qmt2.jsonl" --chain 4 --n 200 --exemplars 8 --conc 4 > "$O/$b/qmt2.out" 2>&1
        rc=$?; docker logs -t --since "$t0" white-whale-bench 2>&1 | gzip > "$O/$b/qmt2.engine.log.gz"
        curl -s -m 20 -H "Authorization: Bearer $API_KEY" "$BASE/metrics" > "$O/$b/qmt2.metrics-after.json"
    elif [[ $a == QMT* ]]; then
        b=${a#QMT }; t0=$(date -Is)
        timeout 580 python3 -I benchmarks/harness/quality_multiturn.py --out "$O/$b/qmt.jsonl" --n 200 --conc 4 > "$O/$b/qmt.out" 2>&1
        rc=$?; docker logs -t --since "$t0" white-whale-bench 2>&1 | gzip > "$O/$b/qmt.engine.log.gz"
    elif [[ $a == GB3* ]]; then
        b=${a#GB3 }; t0=$(date -Is)
        curl -s -m 20 -H "Authorization: Bearer $API_KEY" "$BASE/metrics" > "$O/$b/gb3.metrics-before.json"
        free -b > "$O/$b/gb3.free-before.txt"
        timeout 590 python3 -I tools/app_build.py --base "$BASE" --tasks plan-configurator-state --clients 6 --history 100000 \
            --max-tokens 4096 --log-cmd "docker logs -t --since {since} white-whale-bench" > "$O/$b/gb3.jsonl" 2> "$O/$b/gb3.err"
        rc=$?; docker logs -t --since "$t0" white-whale-bench 2>&1 | gzip > "$O/$b/gb3.engine.log.gz"
        curl -s -m 20 -H "Authorization: Bearer $API_KEY" "$BASE/metrics" > "$O/$b/gb3.metrics-after.json"
        free -b > "$O/$b/gb3.free-after.txt"
    elif [[ $a == FLIP* ]]; then
        python3 -I benchmarks/harness/warm_bracket.py flip "${a#FLIP }" --base "$BASE" >> "$O/runner.log" 2>&1; rc=$?
        echo "$(date -Is) flip ${a#FLIP } rc=$rc" >> "$O/runner.log"
    else
        # shellcheck disable=SC2086
        env -u SHELLOPTS bash benchmarks/harness/turn_ttft.sh $a > "$O/steps/$name-$i-$(echo "$a" | cut -c1-60 | tr ' =/' '_-_').log" 2>&1
        rc=$?
    fi
    x1=$(xid_count)
    echo "$(date -Is) done rc=$rc: $a (Xid $x1)"
    [ "$x0" = "$x1" ] || { echo "$(date -Is) Xid $x0 -> $x1: stop"; touch "$O/FAULT"; exit 3; }
    [ $rc = 0 ] || exit $rc
done
echo "$(date -Is) QUEUE DONE"
