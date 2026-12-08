#!/bin/bash
# r80 session 2: cold bracket C1 / X1 (DS4_PREFILL_COPY_HIDE=1) / X2 (DS4_PROMPT_ORDER=arrival, HEAD_PARALLEL_MIXED default on)
# / C2 / X4 (X1 + X2; lanes dropped: go-on failed) / C3, kind full (prime, C6 x2, C1 x2, 25k x2, 100k needle, single prompts
# 60k/196k/505k x2; essays for the controls, X2 and X4), DS4_PREFILL_TIMING=1 + DS4_STEP_TIMING=1 in every arm; then the
# X2 poison boot XP (six-stream prime, DS4_DECODE_ARENA_POISON=1). No restore (nsys captures follow).
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r80-20261208
I="WT=/tmp/ds4-r80,DS4_IMAGE=ds4-flash-rs:tp2-r80-cand-20261208,DS4_STEP_TIMING=1,DS4_PREFILL_TIMING=1"
K="CHECK=--off,CHECK=--arena2"
echo "$(date -Is) session 2 start xid=$(journalctl -k -b 2>/dev/null | grep -ci xid)" >> $O/runner.log
NO_RESTORE=1 env -u SHELLOPTS bash $O/session.sh \
  "C1:full,$I,ESSAY=1,$K" \
  "X1:full,$I,DS4_PREFILL_COPY_HIDE=1,$K" \
  "X2:full,$I,DS4_PROMPT_ORDER=arrival,ESSAY=1,$K" \
  "C2:full,$I,ESSAY=1,$K" \
  "X4:full,$I,DS4_PREFILL_COPY_HIDE=1,DS4_PROMPT_ORDER=arrival,ESSAY=1,$K" \
  "C3:full,$I,ESSAY=1,$K" \
  "XP:primet,$I,DS4_PROMPT_ORDER=arrival,DS4_DECODE_ARENA_POISON=1,$K"
mv $O/SESSION-DONE $O/S2-DONE 2>/dev/null
