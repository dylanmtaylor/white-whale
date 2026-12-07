#!/bin/bash
# run2.sh: r70 nsys light-trace gates (GC control, G1 HC side stream, G2 prompt buffer release, G3 hop fusion, G4 all three,
# GS = DS4_DECODE_TP=1 with arena off for the R4-6 ledger), then the R4-6 screen (run-screen.sh: SA / XS / SB).
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r70-20261206
W=/tmp/ds4-r70; IMG=ds4-flash-rs:tp2-r70-cand-20261206
C="WT=$W,DS4_IMAGE=$IMG,DS4_STEP_TIMING=1"; K="CHECK=--off,CHECK=--fs"
HF="DS4_HOP_FUSION=staging,tp,DS4_HOP_FUSION_MODE=flag,DS4_HOP_FUSION_TP_RETURN=direct"
env -u SHELLOPTS bash $O/gate.sh \
  "GC:gate,$C,$K,CHECK=--arena2,CHECK=--nohc,CHECK=--nohf,CHECK=--nopbr" \
  "G1:gate,$C,DS4_HC_SIDE_STREAM=1,$K,CHECK=--arena2,CHECK=--hc" \
  "G2:gate,$C,DS4_PROMPT_BUFFER_RELEASE=1,$K,CHECK=--arena2,CHECK=--pbr" \
  "G3:gate,$C,$HF,$K,CHECK=--arena2,CHECK=--hf" \
  "G4:gate,$C,DS4_HC_SIDE_STREAM=1,DS4_PROMPT_BUFFER_RELEASE=1,$HF,$K,CHECK=--arena2,CHECK=--hc,CHECK=--hf,CHECK=--pbr" \
  "GS:gate,$C,DS4_DECODE_ARENA=0,DS4_DECODE_TP=1,$K"
for g in G1 G4 GC; do
  [ -e /tmp/r70-nsys/$g-c1.sqlite ] || continue
  for c in c1 c6; do python3 $W/benchmarks/harness/analysis/nsys_hc_tail.py /tmp/r70-nsys/$g-$c.sqlite > $O/$g-$c.hc-tail.txt 2>&1; done
done
env -u SHELLOPTS bash $O/run-screen.sh
touch $O/RUN2-DONE
