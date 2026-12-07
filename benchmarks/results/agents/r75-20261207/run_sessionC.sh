#!/bin/bash
# r75 step 7 recaptures: GX1-c1 held no kernel records and GX3-c1 left 5.2 ms of its path unresolved, so C1-only light
# captures (kind gatec1) of a same-state control and both arms; GC-c6's first step had 37/40 layers ranged, so a second
# full control gate and a second X7 gate (2 samples max) for the step-tail host check.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r75-20261207
C="WT=/tmp/ds4-r75,DS4_IMAGE=ds4-flash-rs:tp2-r75-cand-20261207,DS4_STEP_TIMING=1"
K="CHECK=--off,CHECK=--arena2"
echo "$(date -Is) session C start xid=$(journalctl -k -b 2>/dev/null | grep -ci xid)" >> $O/runner.log
env -u SHELLOPTS bash $O/session.sh \
  "GCC:gatec1,$C,$K" \
  "GX1C:gatec1,$C,DS4_EXPAND_PREPARE_V2=1,$K" \
  "GX3C:gatec1,$C,DS4_FAST_ATTN_V2=1,$K" \
  "GC2:gate,$C,$K" \
  "GX7b:gate,$C,DS4_SPLIT_ARGMAX=1,$K"
mv $O/SESSION-DONE $O/SESSIONC-DONE
