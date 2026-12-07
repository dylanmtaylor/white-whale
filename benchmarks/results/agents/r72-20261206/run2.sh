#!/bin/bash
# run2.sh: r72 diagnostic nsys light-trace pair (no arm beat both controls, so this is not a promotion gate): GC = production
# r71 env on the candidate image, GX2 = + DS4_HOP_FUSION_STAGING=direct DS4_HOP_FUSION_TP_INPUT=direct. kind gate (cold prime,
# C6 capture, C1 capture), ledgers + kstats.py per capture.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r72-20261206
W=/tmp/ds4-direct-staging; IMG=ds4-flash-rs:tp2-r72-cand-20261206
C="WT=$W,DS4_IMAGE=$IMG,DS4_STEP_TIMING=1"
K="CHECK=--off,CHECK=--arena2,CHECK=--fs,CHECK=--hc,CHECK=--hf,CHECK=--pbr,CHECK=--hfc,CHECK=--hfcmode:push,CHECK=--rows:48"
rm -f $O/RUN2-DONE
echo "$(date -Is) gate start xid=$(journalctl -k -b | grep -ci xid) arms=${ARMS:-GC GX2}" >> $O/runner.log
if [ -n "${ARMS:-}" ]; then env -u SHELLOPTS bash $O/gate.sh $ARMS
else env -u SHELLOPTS bash $O/gate.sh "GC:gate,$C,$K,CHECK=--nosd,CHECK=--notpi" \
  "GX2:gate,$C,DS4_HOP_FUSION_STAGING=direct,DS4_HOP_FUSION_TP_INPUT=direct,$K,CHECK=--sd,CHECK=--tpi"; fi
touch $O/RUN2-DONE
