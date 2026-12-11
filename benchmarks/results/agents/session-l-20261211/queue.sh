#!/bin/bash
# queue.sh <name> "<args>" ...: run turn_ttft.sh steps in order (each < 10 min); stop at FAULT / non-zero exit.
# Special args: "QMT <boot>" multi-turn GSM8K (200 q, conc 4); "QMTC <boot> <label>" many-clip cold solo (6 q, conc 1,
# --vary-exemplars, --exemplar-start from EXSTART env per label); "FLIP <spec>" warm_bracket.py flip on the held engine.
O=/home/theo/llm/white-whale/benchmarks/results/agents/session-l-20261211
cd /home/theo/llm/white-whale
export WW_IMAGE=${WW_IMAGE:?} WW_BENCH_OUT=$O STOP_PRODUCTION=1
source benchmarks/harness/lib.sh; load_key >/dev/null 2>&1
name=$1; shift
i=0
for a in "$@"; do
    i=$((i + 1))
    [ -e "$O/FAULT" ] && { echo "$(date -Is) FAULT present, stop"; exit 1; }
    echo "$(date -Is) start: $a"
    if [[ $a == QMTC* ]]; then
        set -- $a; b=$2; lab=$3; st=$4; t0=$(date -Is)
        timeout 580 python3 -I benchmarks/harness/quality_multiturn.py --out "$O/$b/qmtc-$lab.jsonl" --n 6 --conc 1 --vary-exemplars --exemplar-start "$st" > "$O/$b/qmtc-$lab.out" 2>&1
        rc=$?; docker logs -t --since "$t0" white-whale-bench 2>&1 | gzip > "$O/$b/qmtc-$lab.engine.log.gz"
    elif [[ $a == QMT* ]]; then
        b=${a#QMT }; t0=$(date -Is)
        timeout 580 python3 -I benchmarks/harness/quality_multiturn.py --out "$O/$b/qmt.jsonl" --n 200 --conc 4 > "$O/$b/qmt.out" 2>&1
        rc=$?; docker logs -t --since "$t0" white-whale-bench 2>&1 | gzip > "$O/$b/qmt.engine.log.gz"
    elif [[ $a == CHAIN* ]]; then
        set -- $a; b=$2; st=$3; lab=$4; t0=$(date -Is)
        timeout 580 python3 -I benchmarks/harness/turn_ttft.py chain --src "$O/J-B" --step "$st" --base "$BASE" \
            --log-cmd "docker logs -t --since {since} white-whale-bench" > "$O/$b/chain-$st-$lab.jsonl" 2> "$O/$b/chain-$st-$lab.err"
        rc=$?; docker logs -t --since "$t0" white-whale-bench 2>&1 | gzip > "$O/$b/chain-$st-$lab.engine.log.gz"
    elif [[ $a == FLIP* ]]; then
        python3 -I benchmarks/harness/warm_bracket.py flip "${a#FLIP }" --base "$BASE" >> "$O/runner.log" 2>&1; rc=$?
        echo "$(date -Is) flip ${a#FLIP } rc=$rc" >> "$O/runner.log"
    else
        # shellcheck disable=SC2086
        env -u SHELLOPTS bash benchmarks/harness/turn_ttft.sh $a > "$O/steps/$name-$i-$(echo "$a" | cut -c1-60 | tr ' =/' '_-_').log" 2>&1
        rc=$?
    fi
    echo "$(date -Is) done rc=$rc: $a"
    [ $rc = 0 ] || exit $rc
done
echo "$(date -Is) QUEUE DONE"
