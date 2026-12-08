#!/bin/bash
# r80 session 1: production-equivalence control CC (candidate image, flags unset, full phase set incl. essays), then the
# lanes go-on: L1 (lanes unset) / L2 (DS4_PROMPT_LANES=2): warm-up, 2 x 60k and 2 x 196k concurrent cold pairs, two seeds
# each, DS4_PREFILL_TIMING=1; L2N: nsys light capture of a 2 x 60k pair window. No restore (session 2 follows).
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r80-20261208
I="WT=/tmp/ds4-r80,DS4_IMAGE=ds4-flash-rs:tp2-r80-cand-20261208,DS4_STEP_TIMING=1"
echo "$(date -Is) session 1 start xid=$(journalctl -k -b 2>/dev/null | grep -ci xid)" >> $O/runner.log
NO_RESTORE=1 env -u SHELLOPTS bash $O/session.sh \
  "CC:full,$I,ESSAY=1,CHECK=--off,CHECK=--arena2" \
  "L1:lanes,$I,DS4_PREFILL_TIMING=1,CHECK=--off" \
  "L2:lanes,$I,DS4_PROMPT_LANES=2,DS4_PREFILL_TIMING=1,CHECK=--off" \
  "L2N:lanesns,$I,DS4_PROMPT_LANES=2,CHECK=--off"
mv $O/SESSION-DONE $O/S1-DONE 2>/dev/null
