#!/bin/bash
# run1.sh: r73 safety boots on candidate/r73 (fea1148, image ds4-flash-rs:tp2-r73-cand-20261207; worktree production.env = r71).
#   V  meminfo verify boot: DS4_MEMINFO_CACHE=2 DS4_MEMINFO_CACHE_VERIFY=1 (kind verify: prime, C6 1, C1 1, 25k 1); mv.py gate.
#   PB poison: DS4_UPLOAD_STREAM=attn,route DS4_DECODE_ARENA_POISON=1 (kind poison2: prime + one C6 wave)
#   PS poison: DS4_SPLIT_ARGMAX=1 DS4_DECODE_ARENA_POISON=1 (kind poison2)
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r73-20261207
W=/tmp/ds4-r73; IMG=ds4-flash-rs:tp2-r73-cand-20261207
C="WT=$W,DS4_IMAGE=$IMG,DS4_STEP_TIMING=1"
K="CHECK=--off,CHECK=--arena2,CHECK=--fs,CHECK=--hc,CHECK=--hf,CHECK=--pbr,CHECK=--hfc,CHECK=--hfcmode:push,CHECK=--rows:48,CHECK=--nosd,CHECK=--notpi"
rm -f $O/RUN1-DONE
echo "$(date -Is) run1 start xid=$(journalctl -k -b | grep -ci xid) arms=${ARMS:-all}" >> $O/runner.log
if [ -n "${ARMS:-}" ]; then env -u SHELLOPTS bash $O/session.sh $ARMS
else env -u SHELLOPTS bash $O/session.sh \
  "V:verify,$C,DS4_MEMINFO_CACHE=2,DS4_MEMINFO_CACHE_VERIFY=1,$K,CHECK=--mi,CHECK=--nous,CHECK=--nosa" \
  "PB:poison2,$C,DS4_UPLOAD_STREAM=attn,route,DS4_DECODE_ARENA_POISON=1,$K,CHECK=--us:route,CHECK=--nomi,CHECK=--nosa" \
  "PS:poison2,$C,DS4_SPLIT_ARGMAX=1,DS4_DECODE_ARENA_POISON=1,$K,CHECK=--sa,CHECK=--nomi,CHECK=--nous"
fi
python3 -I $O/mv.py $O V > $O/V.mv.json 2>&1
echo "$(date -Is) run1 done; xid=$(journalctl -k -b | grep -ci xid) $(docker ps --format '{{.Names}} {{.Image}}' | grep dsv41)" >> $O/runner.log
touch $O/RUN1-DONE
