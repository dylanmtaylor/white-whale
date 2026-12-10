#!/bin/bash
# app_arm.sh LABEL SETJSON TASKS TEMP [extra app_build args]: one app_build pass (C1) on the held engine.
L=$1; S=$2; T=$3; TEMP=$4; shift 4
D=${ARMDIR:?}; mkdir -p $D
H=/tmp/sesse/ww.py; W=/home/theo/llm/white-whale
echo "$(date +%T) $L start set=$S tasks=$T temp=$TEMP $*" >> $D/arms.log
python3 $H flags "$S" > $D/$L.flags.json || { echo "$L FLAG ERROR $(cat $D/$L.flags.json)" >> $D/arms.log; exit 4; }
python3 $H metrics $D/$L.m0.json
since=$(date -u +%Y-%m-%dT%H:%M:%SZ)
seed=(); [ "$TEMP" != 0 ] && seed=(--seed-base ${SEEDBASE:-20261210})
python3 $W/tools/app_build.py --tasks $T --temperature $TEMP "${seed[@]}" "$@" --transcripts $D/$L-tr \
  --log-cmd 'docker logs -t --since {since} white-whale-bench' > $D/$L.jsonl 2> $D/$L.err
rc=$?
python3 $H metrics $D/$L.m1.json
docker logs -t --since $since white-whale-bench > $D/$L.engine.log 2>&1
x=$(journalctl -k --no-pager | grep -c 'NVRM: Xid')
python3 - "$D/$L.jsonl" "$L" "$x" "$rc" >> $D/arms.log <<'PY'
import json,sys
recs=[json.loads(l) for l in open(sys.argv[1]) if l.strip()]
s=[r for r in recs if r.get("summary")]
s=s[-1] if s else {}
keys=("decode_tok_s","wall_tok_s","tokens_per_step","accepted_per_step","proposed_per_step","thinking_share","output_tokens","reasoning_tokens","tool_calls","tool_call_errors","errors","sha256","wall_s")
print(sys.argv[2], "rc", sys.argv[4], "xid", sys.argv[3], json.dumps({k:s.get(k) for k in keys}))
PY
echo "$(date +%T) $L end" >> $D/arms.log
