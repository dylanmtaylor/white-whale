#!/bin/bash
# Session F C arms on the held ilv engine: planning --clients 3 greedy, C / X1024 / C on first-pass history seeds 101/102/103,
# then X1024 on the default history seed (identity vs session D's C3 reference 6a67ed038993).
R=/home/theo/llm/white-whale/benchmarks/results/agents/session-f-20261210
until [ -e $R/wb2/HOLDING ]; do [ -e $R/ilv/DONE ] && exit 2; sleep 20; done
D=$R/ilv; H=/tmp/sessf/ww.py; W=/tmp/ww-ilv-f
arm() { # LABEL SETJSON HISTSEED
  local L=$1 S=$2 HS=$3
  echo "$(date +%T) $L start set=$S history-seed=$HS" >> $D/arms.log
  python3 $H flags "$S" > $D/$L.flags.json || { echo "$L FLAG ERROR" >> $D/arms.log; return 4; }
  python3 $H metrics $D/$L.m0.json; local since=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  local hs=(); [ -n "$HS" ] && hs=(--history-seed $HS)
  python3 $W/tools/app_build.py --tasks planning --clients 3 "${hs[@]}" --transcripts $D/$L-tr \
    --log-cmd 'docker logs -t --since {since} white-whale-bench' > $D/$L.jsonl 2> $D/$L.err
  echo "$(date +%T) $L rc=$? xid=$(journalctl -k --no-pager | grep -c 'NVRM: Xid')" >> $D/arms.log
  python3 $H metrics $D/$L.m1.json
  docker logs -t --since $since white-whale-bench 2>&1 | gzip > $D/$L.engine.log.gz
}
X='{"WW_PREFILL_INTERLEAVE":"1","WW_PREFILL_INTERLEAVE_ROWS":"1024"}'
arm C1 '{}' 101
arm X1024 "$X" 102
arm C2 '{}' 103
arm X1024-id "$X" ""
echo DONE >> $D/arms.log
