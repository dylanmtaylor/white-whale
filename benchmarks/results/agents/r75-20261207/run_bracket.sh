#!/bin/bash
# r75 step 6: bracket on the candidate image, production env + DS4_STEP_TIMING=1 DS4_MOE_STATS=0, fresh prefix tier,
# GPU core dumps + user core pipe, hang watchdog; kind abx = prime, C6 404k x2, C1 404k x2, 25k x2.
# Arms: C / X1 / X2 / X3 / C / X4a / X4b / X5 / C / X6 / X7 / XT40 / XT48 / C  (XALL / C in a second session).
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r75-20261207
C="WT=/tmp/ds4-r75,DS4_IMAGE=ds4-flash-rs:tp2-r75-cand-20261207,DS4_STEP_TIMING=1"
K="CHECK=--off,CHECK=--arena2"
echo "$(date -Is) bracket session start xid=$(journalctl -k -b 2>/dev/null | grep -ci xid)" >> $O/runner.log
env -u SHELLOPTS bash $O/session.sh \
  "BC1:abx,$C,$K" \
  "BX1:abx,$C,DS4_EXPAND_PREPARE_V2=1,$K" \
  "BX2:abx,$C,DS4_STABLE_DOT_WS=1,DS4_ROUTE_TOPK_V2=1,$K" \
  "BX3:abx,$C,DS4_FAST_ATTN_V2=1,$K" \
  "BC2:abx,$C,$K" \
  "BX4a:abx,$C,DS4_INDEX_SELECT_BATCH=1,$K" \
  "BX4b:abx,$C,DS4_INDEX_SELECT_BATCH=1,DS4_INDEX_SELECT_RADIX=1,$K" \
  "BX5:abx,$C,DS4_EXPERT_GRID_FIT=1,$K" \
  "BC3:abx,$C,$K" \
  "BX6:abx,$C,DS4_QKV_PREP_FUSE=1,$K" \
  "BX7:abx,$C,DS4_SPLIT_ARGMAX=1,$K" \
  "BXT40:abx,$C,DS4_VERIFY_MX_TILES_UPTO=40,$K" \
  "BXT48:abx,$C,DS4_VERIFY_MX_TILES_UPTO=48,$K" \
  "BC4:abx,$C,$K"
mv $O/SESSION-DONE $O/BRACKET-DONE
