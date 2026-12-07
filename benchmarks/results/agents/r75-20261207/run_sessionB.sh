#!/bin/bash
# r75 step 6b/7: poison boot of the combined arm, XALL / C bracket, then light-nsys gates (kind gate: DS4_NVTX=1,
# nsys-light.yml, 6 s C6 + 2.5 s C1 + 3 s 25k captures, written to /tmp/r75/nsys) on a control and on every arm that
# beat its neighbouring controls. XALL = X1 + X2 + X3 + X4b + X5 + X6 + X7 + XT48.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r75-20261207
C="WT=/tmp/ds4-r75,DS4_IMAGE=ds4-flash-rs:tp2-r75-cand-20261207,DS4_STEP_TIMING=1"
K="CHECK=--off,CHECK=--arena2"
ALL="DS4_EXPAND_PREPARE_V2=1,DS4_STABLE_DOT_WS=1,DS4_ROUTE_TOPK_V2=1,DS4_FAST_ATTN_V2=1,DS4_INDEX_SELECT_BATCH=1,DS4_INDEX_SELECT_RADIX=1,DS4_EXPERT_GRID_FIT=1,DS4_QKV_PREP_FUSE=1,DS4_SPLIT_ARGMAX=1,DS4_VERIFY_MX_TILES_UPTO=48"
echo "$(date -Is) session B start xid=$(journalctl -k -b 2>/dev/null | grep -ci xid)" >> $O/runner.log
env -u SHELLOPTS bash $O/session.sh \
  "PALL:poison,$C,DS4_DECODE_ARENA_POISON=1,$ALL,$K" \
  "BXALL:abx,$C,$ALL,$K" \
  "BC5:abx,$C,$K" \
  "GC:gate,$C,$K" \
  "GX1:gate,$C,DS4_EXPAND_PREPARE_V2=1,$K" \
  "GX2:gate,$C,DS4_STABLE_DOT_WS=1,DS4_ROUTE_TOPK_V2=1,$K" \
  "GX3:gate,$C,DS4_FAST_ATTN_V2=1,$K" \
  "GX4b:gate,$C,DS4_INDEX_SELECT_BATCH=1,DS4_INDEX_SELECT_RADIX=1,$K" \
  "GX5:gate,$C,DS4_EXPERT_GRID_FIT=1,$K" \
  "GX6:gate,$C,DS4_QKV_PREP_FUSE=1,$K" \
  "GX7:gate,$C,DS4_SPLIT_ARGMAX=1,$K" \
  "GXT48:gate,$C,DS4_VERIFY_MX_TILES_UPTO=48,$K" \
  "GXALL:gate,$C,$ALL,$K"
mv $O/SESSION-DONE $O/SESSIONB-DONE
