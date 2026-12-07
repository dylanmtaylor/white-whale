#!/bin/bash
# run4.sh: r73 follow-ups. XAB = the promotion candidate without split argmax (XC failed its C6 nsys gate: step-tail host
# +0.30 ms, cudaEventSynchronize +0.11 ms on the traced path), one abx boot against the C / D controls. Then the C1-only
# recapture for GXB1 (its C1 capture held no kernel records): GXB1C (XB1 config) and GCC (same-state control), kind gatec1.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r73-20261207
W=/tmp/ds4-r73; IMG=ds4-flash-rs:tp2-r73-cand-20261207
C="WT=$W,DS4_IMAGE=$IMG,DS4_STEP_TIMING=1"
K="CHECK=--off,CHECK=--arena2,CHECK=--fs,CHECK=--hc,CHECK=--hf,CHECK=--pbr,CHECK=--hfc,CHECK=--hfcmode:push,CHECK=--rows:48,CHECK=--nosd,CHECK=--notpi"
rm -f $O/RUN4-DONE
echo "$(date -Is) run4 start xid=$(journalctl -k -b | grep -ci xid)" >> $O/runner.log
env -u SHELLOPTS bash $O/session.sh "XAB:abx,$C,DS4_MEMINFO_CACHE=2,DS4_RES_ACQUIRE_LITE=1,CHECK=--mi,DS4_UPLOAD_STREAM=attn,route,CHECK=--us:route,$K,CHECK=--nosa"
env -u SHELLOPTS bash $O/gate.sh "GXB1C:gatec1,$C,DS4_UPLOAD_STREAM=attn,CHECK=--us,$K,CHECK=--nomi,CHECK=--nosa" \
  "GCC:gatec1,$C,$K,CHECK=--nomi,CHECK=--nous,CHECK=--nosa"
for s in GXB1C GCC; do f=/tmp/r73-nsys/$s-c1.sqlite; [ -e $f ] && python3 -I $O/fcheck.py $f > $O/$s-c1.fcheck.json 2>&1; done
echo "$(date -Is) run4 done; xid=$(journalctl -k -b | grep -ci xid) $(docker ps --format '{{.Names}} {{.Image}}' | grep dsv41)" >> $O/runner.log
touch $O/RUN4-DONE
