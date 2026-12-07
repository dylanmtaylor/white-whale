#!/bin/bash
# run3.sh: r73 nsys light-trace gates (kind gate: DS4_NVTX=1, cold 404k prime, C6 capture 6 s 3 s into wave 1, C1 capture
# 2.5 s 0.4 s into wave 1) on candidate/r73. GC = control; G<arm> = each arm that is >= the controls (ARMS overrides).
# GXALL = XA + XB2 + XC. Ledgers (--layers --pairs), kstats.py and fcheck.py per capture.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r73-20261207
W=/tmp/ds4-r73; IMG=ds4-flash-rs:tp2-r73-cand-20261207
C="WT=$W,DS4_IMAGE=$IMG,DS4_STEP_TIMING=1"
K="CHECK=--off,CHECK=--arena2,CHECK=--fs,CHECK=--hc,CHECK=--hf,CHECK=--pbr,CHECK=--hfc,CHECK=--hfcmode:push,CHECK=--rows:48,CHECK=--nosd,CHECK=--notpi"
GC="GC:gate,$C,$K,CHECK=--nomi,CHECK=--nous,CHECK=--nosa"
GXA="GXA:gate,$C,DS4_MEMINFO_CACHE=2,DS4_RES_ACQUIRE_LITE=1,CHECK=--mi,$K,CHECK=--nous,CHECK=--nosa"
GXB1="GXB1:gate,$C,DS4_UPLOAD_STREAM=attn,CHECK=--us,$K,CHECK=--nomi,CHECK=--nosa"
GXB2="GXB2:gate,$C,DS4_UPLOAD_STREAM=attn,route,CHECK=--us:route,$K,CHECK=--nomi,CHECK=--nosa"
GXC="GXC:gate,$C,DS4_SPLIT_ARGMAX=1,CHECK=--sa,$K,CHECK=--nomi,CHECK=--nous"
GXALL="GXALL:gate,$C,DS4_MEMINFO_CACHE=2,DS4_RES_ACQUIRE_LITE=1,CHECK=--mi,DS4_UPLOAD_STREAM=attn,route,CHECK=--us:route,DS4_SPLIT_ARGMAX=1,CHECK=--sa,$K"
rm -f $O/RUN3-DONE
echo "$(date -Is) gate start xid=$(journalctl -k -b | grep -ci xid) sel=${SEL:-GC GXA GXB1 GXB2 GXC}" >> $O/runner.log
specs=(); for s in ${SEL:-GC GXA GXB1 GXB2 GXC}; do specs+=("${!s}"); done
env -u SHELLOPTS bash $O/gate.sh "${specs[@]}"
for s in ${SEL:-GC GXA GXB1 GXB2 GXC}; do for c in c6 c1; do f=/tmp/r73-nsys/$s-$c.sqlite; [ -e $f ] && python3 -I $O/fcheck.py $f > $O/$s-$c.fcheck.json 2>&1; done; done
touch $O/RUN3-DONE
