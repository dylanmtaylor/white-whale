#!/bin/bash
# r80 session 6 (after session 5): copy-hide follow-up before a verdict (design section 10: the prime gained < 7 s ->
# check the nsys arm, try DS4_PREFILL_COPY_HIDE_SLICES=16): CN / XN nsys light prime captures (one 8 s window 100 s
# after six prefill) on the candidate image, flags unset / DS4_PREFILL_COPY_HIDE=1; XS16 prime with 16 slices.
# Restores production at the end.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r80-20261208
while [ ! -e $O/S5-DONE ] && [ ! -e $O/SESSION-STOPPED ]; do sleep 10; done
[ -e $O/S5-DONE ] || { echo "$(date -Is) session 6 not started: session 5 stopped" >> $O/runner.log; bash $O/restore.sh; exit 1; }
I="WT=/tmp/ds4-r80,DS4_IMAGE=ds4-flash-rs:tp2-r80-cand-20261208,DS4_STEP_TIMING=1,DS4_PREFILL_TIMING=1"
echo "$(date -Is) session 6 start xid=$(journalctl -k -b 2>/dev/null | grep -ci xid)" >> $O/runner.log
CAPS="100:8" env -u SHELLOPTS bash $O/session.sh \
  "CN:primens,$I,CHECK=--off" \
  "XN:primens,$I,DS4_PREFILL_COPY_HIDE=1,CHECK=--off" \
  "XS16:primet,$I,DS4_PREFILL_COPY_HIDE=1,DS4_PREFILL_COPY_HIDE_SLICES=16,CHECK=--off,CHECK=--arena2"
mv $O/SESSION-DONE $O/S6-DONE 2>/dev/null
