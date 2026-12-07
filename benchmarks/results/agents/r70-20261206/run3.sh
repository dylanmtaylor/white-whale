#!/bin/bash
# run3.sh: r70 C1 recaptures (kind gatec1) for G1 (HC side stream) and GS (DS4_DECODE_TP=1, arena off), whose C1 captures
# in run2 held no kernel records; then hc-tail on G1C-c1.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r70-20261206
W=/tmp/ds4-r70; IMG=ds4-flash-rs:tp2-r70-cand-20261206
C="WT=$W,DS4_IMAGE=$IMG,DS4_STEP_TIMING=1"; K="CHECK=--off,CHECK=--fs"
env -u SHELLOPTS bash $O/gate.sh "G1C:gatec1,$C,DS4_HC_SIDE_STREAM=1,$K,CHECK=--arena2,CHECK=--hc" "GSC:gatec1,$C,DS4_DECODE_ARENA=0,DS4_DECODE_TP=1,$K"
python3 $W/benchmarks/harness/analysis/nsys_hc_tail.py /tmp/r70-nsys/G1C-c1.sqlite > $O/G1C-c1.hc-tail.txt 2>&1
touch $O/RUN3-DONE
