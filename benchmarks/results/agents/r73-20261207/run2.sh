#!/bin/bash
# run2.sh: r73 bracket on candidate/r73 (image ds4-flash-rs:tp2-r73-cand-20261207, worktree production.env = r71 production),
# every boot + DS4_STEP_TIMING=1 DS4_MOE_STATS=0, fresh prefix tier, GPU cores, hang watchdog. kind abx (cold 404k prime,
# C6 404k 2 rounds, C1 404k 2 rounds, 25k C6 WAVES=2).
#   C control / XA DS4_MEMINFO_CACHE=2 DS4_RES_ACQUIRE_LITE=1 (only when XA=1: the V verify gate passed) /
#   XB1 DS4_UPLOAD_STREAM=attn / XB2 DS4_UPLOAD_STREAM=attn,route / XC DS4_SPLIT_ARGMAX=1 /
#   XALL winners so far combined (pick-xall.py; SKIP when fewer than two flags beat C) / D control.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r73-20261207
W=/tmp/ds4-r73; IMG=ds4-flash-rs:tp2-r73-cand-20261207
C="WT=$W,DS4_IMAGE=$IMG,DS4_STEP_TIMING=1"
K="CHECK=--off,CHECK=--arena2,CHECK=--fs,CHECK=--hc,CHECK=--hf,CHECK=--pbr,CHECK=--hfc,CHECK=--hfcmode:push,CHECK=--rows:48,CHECK=--nosd,CHECK=--notpi"
export ENV_XA=",DS4_MEMINFO_CACHE=2,DS4_RES_ACQUIRE_LITE=1,CHECK=--mi"
export ENV_XB1=",DS4_UPLOAD_STREAM=attn,CHECK=--us"
export ENV_XB2=",DS4_UPLOAD_STREAM=attn,route,CHECK=--us:route"
export ENV_XC=",DS4_SPLIT_ARGMAX=1,CHECK=--sa"
export XALL_BASE="XALL:abx,$C,$K"
rm -f $O/RUN2-DONE
echo "$(date -Is) run2 start xid=$(journalctl -k -b | grep -ci xid) XA=${XA:-0} arms=${ARMS:-all}" >> $O/runner.log
if [ -n "${ARMS:-}" ]; then env -u SHELLOPTS bash $O/session.sh $ARMS
else
  arms=("C:abx,$C,$K,CHECK=--nomi,CHECK=--nous,CHECK=--nosa")
  [ "${XA:-0}" = 1 ] && arms+=("XA:abx,$C$ENV_XA,$K,CHECK=--nous,CHECK=--nosa")
  arms+=("XB1:abx,$C$ENV_XB1,$K,CHECK=--nomi,CHECK=--nosa" "XB2:abx,$C$ENV_XB2,$K,CHECK=--nomi,CHECK=--nosa"
         "XC:abx,$C$ENV_XC,$K,CHECK=--nomi,CHECK=--nous" "@$O/XALL.spec" "D:abx,$C,$K,CHECK=--nomi,CHECK=--nous,CHECK=--nosa")
  env -u SHELLOPTS bash $O/session.sh "${arms[@]}"
fi
echo "$(date -Is) run2 done; xid=$(journalctl -k -b | grep -ci xid) $(docker ps --format '{{.Names}} {{.Image}}' | grep dsv41)" >> $O/runner.log
touch $O/RUN2-DONE
