#!/bin/bash
# r80 session 4 = session 3 again after X2b (100k needle depth 0.95 got HTTP 500, error body not recorded:
# needle_hash.py now records the body; X2 reruns the same phase sequence to reproduce it): X2 / C2 / X4 / C3, then the poison boot XP.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r80-20261208
I="WT=/tmp/ds4-r80,DS4_IMAGE=ds4-flash-rs:tp2-r80-cand-20261208,DS4_STEP_TIMING=1,DS4_PREFILL_TIMING=1"
K="CHECK=--off,CHECK=--arena2"
echo "$(date -Is) session 4 start xid=$(journalctl -k -b 2>/dev/null | grep -ci xid)" >> $O/runner.log
NO_RESTORE=1 env -u SHELLOPTS bash $O/session.sh \
  "X2:full,$I,DS4_PROMPT_ORDER=arrival,ESSAY=1,$K" \
  "C2:full,$I,ESSAY=1,$K" \
  "X4:full,$I,DS4_PREFILL_COPY_HIDE=1,DS4_PROMPT_ORDER=arrival,ESSAY=1,$K" \
  "C3:full,$I,ESSAY=1,$K" \
  "XP:primet,$I,DS4_PROMPT_ORDER=arrival,DS4_DECODE_ARENA_POISON=1,$K"
mv $O/SESSION-DONE $O/S4-DONE 2>/dev/null
