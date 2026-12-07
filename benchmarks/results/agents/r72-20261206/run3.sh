#!/bin/bash
# run3.sh: r72 C1-only recapture (kind gatec1): GX2's C1 capture held no kernel records (known artefact). GX2C = X2 config,
# GCC = same-state C1-only control (production r71 env).
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r72-20261206
W=/tmp/ds4-direct-staging; IMG=ds4-flash-rs:tp2-r72-cand-20261206
C="WT=$W,DS4_IMAGE=$IMG,DS4_STEP_TIMING=1"
K="CHECK=--off,CHECK=--arena2,CHECK=--fs,CHECK=--hc,CHECK=--hf,CHECK=--pbr,CHECK=--hfc,CHECK=--hfcmode:push,CHECK=--rows:48"
rm -f $O/RUN3-DONE
echo "$(date -Is) gatec1 start xid=$(journalctl -k -b | grep -ci xid)" >> $O/runner.log
env -u SHELLOPTS bash $O/gate.sh "GX2C:gatec1,$C,DS4_HOP_FUSION_STAGING=direct,DS4_HOP_FUSION_TP_INPUT=direct,$K,CHECK=--sd,CHECK=--tpi" \
  "GCC:gatec1,$C,$K,CHECK=--nosd,CHECK=--notpi"
touch $O/RUN3-DONE
