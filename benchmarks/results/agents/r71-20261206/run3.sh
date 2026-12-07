#!/bin/bash
# run3.sh: r71 C1 recapture (kind gatec1) for GX1 (collect push), whose C1 capture in run2 held no kernel records.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r71-20261206
W=/tmp/ds4-hop-collect; IMG=ds4-flash-rs:tp2-r71-cand-20261206
C="WT=$W,DS4_IMAGE=$IMG,DS4_STEP_TIMING=1"; K="CHECK=--off,CHECK=--fs,CHECK=--arena2,CHECK=--hc,CHECK=--hf,CHECK=--pbr"
rm -f $O/RUN3-DONE
env -u SHELLOPTS bash $O/gate.sh "GX1C:gatec1,$C,DS4_HOP_FUSION=staging,tp,collect,$K,CHECK=--hfc,CHECK=--hfcmode:push"
touch $O/RUN3-DONE
