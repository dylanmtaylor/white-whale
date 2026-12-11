#!/bin/bash
# ud.sh <boot dir> <label>...: closed-loop planning runs with a 2 s user think time (ud_app_build.py) on the held boot;
# labels g1 g2 (greedy H1 / H2) t1a t1b (T 1, seed 20261210). Files <boot>/ud-<label>.{jsonl,err,engine.log.gz,metrics-*}.
O=/home/theo/llm/white-whale/benchmarks/results/agents/session-n-20261212/p2
cd /home/theo/llm/white-whale
source benchmarks/harness/lib.sh; load_key >/dev/null 2>&1
b=$1; shift
H1=plan-configurator-state,plan-fastapi-review; H2=plan-rust-async,plan-dashboard-spec
for l in "$@"; do
    case $l in
    g1) a="--tasks $H1" ;; g2) a="--tasks $H2" ;;
    t1a) a="--tasks $H1 --temperature 1 --seed-base 20261210" ;; t1b) a="--tasks $H2 --temperature 1 --seed-base 20261210" ;;
    esac
    x0=$(xid_count); t0=$(date -Is); echo "$(date -Is) ud-$l start (Xid $x0)"
    curl -s -m 20 -H "Authorization: Bearer $API_KEY" "$BASE/metrics" > "$O/$b/ud-$l.metrics-before.json"
    # shellcheck disable=SC2086
    timeout 580 python3 -I "$O/ud_app_build.py" --base "$BASE" $a --history 40000 --transcripts "$O/$b/transcripts-ud-$l" \
        --log-cmd 'docker logs -t --since {since} white-whale-bench' > "$O/$b/ud-$l.jsonl" 2> "$O/$b/ud-$l.err"; rc=$?
    curl -s -m 20 -H "Authorization: Bearer $API_KEY" "$BASE/metrics" > "$O/$b/ud-$l.metrics-after.json"
    docker logs -t --since "$t0" white-whale-bench 2>&1 | gzip > "$O/$b/ud-$l.engine.log.gz"
    x1=$(xid_count); echo "$(date -Is) ud-$l rc=$rc (Xid $x1)"
    [ "$x0" = "$x1" ] || { echo "Xid change: stop"; touch "$O/FAULT"; exit 3; }
    [ $rc = 0 ] || exit $rc
done
echo "$(date -Is) UD DONE"
