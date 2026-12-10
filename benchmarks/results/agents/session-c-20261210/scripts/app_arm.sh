#!/bin/bash
# app_arm.sh LABEL SETJSON TASKS CLIENTS TEMP [extra app_build args]: one app_build pass on the held engine.
L=$1; S=$2; T=$3; N=$4; TEMP=$5; shift 5
D=${ARMDIR:-/home/theo/llm/white-whale/benchmarks/results/agents/session-c-20261210/arms2}; mkdir -p $D
H=/tmp/sessd/ww.py; W=/home/theo/llm/white-whale
echo "$(date +%T) $L start set=$S tasks=$T clients=$N temp=$TEMP $*" >> $D/arms.log
python3 $H flags "$S" > $D/$L.flags.json || { echo "$L FLAG ERROR" >> $D/arms.log; exit 4; }
python3 $H metrics $D/$L.m0.json
seed=(); [ "$TEMP" != 0 ] && seed=(--seed-base 20261210)
python3 $W/tools/app_build.py --tasks $T --clients $N --temperature $TEMP "${seed[@]}" "$@" --transcripts $D/$L-tr \
  --log-cmd 'docker logs -t --since {since} white-whale-bench' > $D/$L.jsonl 2> $D/$L.err
rc=$?
python3 $H metrics $D/$L.m1.json
x=$(journalctl -k --no-pager | grep -c Xid)
python3 - "$D/$L.jsonl" "$L" "$x" "$rc" >> $D/arms.log <<'PY'
import json,sys
recs=[json.loads(l) for l in open(sys.argv[1]) if l.strip()]
s=[r for r in recs if r.get("summary")]
s=s[-1] if s else {}
keys=("decode_tok_s","aggregate_tok_s","wall_tok_s","tokens_per_step","accepted_per_step","proposed_per_step","thinking_share","output_tokens","sha256","wall_s")
print(sys.argv[2], "rc", sys.argv[4], "xid", sys.argv[3], json.dumps({k:s.get(k) for k in keys}))
PY
echo "$(date +%T) $L end" >> $D/arms.log
