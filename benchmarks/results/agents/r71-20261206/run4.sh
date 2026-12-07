#!/bin/bash
# run4.sh: r71 C1-only control capture (kind gatec1, production r70 env) so GX1C has a same-state control.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r71-20261206
W=/tmp/ds4-hop-collect; IMG=ds4-flash-rs:tp2-r71-cand-20261206
C="WT=$W,DS4_IMAGE=$IMG,DS4_STEP_TIMING=1"; K="CHECK=--off,CHECK=--fs,CHECK=--arena2,CHECK=--hc,CHECK=--hf,CHECK=--pbr"
rm -f $O/RUN4-DONE
env -u SHELLOPTS bash $O/gate.sh "GCC:gatec1,$C,$K,CHECK=--nohfc"
touch $O/RUN4-DONE
