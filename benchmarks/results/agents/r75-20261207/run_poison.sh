#!/bin/bash
# r75 step 5: four short poison boots (kind poison: C6 404k 1 round (cold six-client prefill in its warm-up wave), C1 1 round),
# DS4_DECODE_ARENA_POISON=1 on the candidate image. check.py --arena2 requires poison_checked > 0 and no POISON CHECK FAILED.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r75-20261207
C="WT=/tmp/ds4-r75,DS4_IMAGE=ds4-flash-rs:tp2-r75-cand-20261207,DS4_STEP_TIMING=1,DS4_DECODE_ARENA_POISON=1"
K="CHECK=--off,CHECK=--arena2"
echo "$(date -Is) poison session start xid=$(journalctl -k -b 2>/dev/null | grep -ci xid)" >> $O/runner.log
env -u SHELLOPTS bash $O/session.sh \
  "P1256:poison,$C,DS4_EXPAND_PREPARE_V2=1,DS4_STABLE_DOT_WS=1,DS4_ROUTE_TOPK_V2=1,DS4_EXPERT_GRID_FIT=1,DS4_QKV_PREP_FUSE=1,$K" \
  "P3:poison,$C,DS4_FAST_ATTN_V2=1,$K" \
  "P4:poison,$C,DS4_INDEX_SELECT_BATCH=1,DS4_INDEX_SELECT_RADIX=1,$K" \
  "P7:poison,$C,DS4_SPLIT_ARGMAX=1,$K"
mv $O/SESSION-DONE $O/POISON-DONE
