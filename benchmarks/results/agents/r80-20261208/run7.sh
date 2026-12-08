#!/bin/bash
# r80 session 7 (after session 6): lanes nsys stream check on a 2 x 196k pair (L2N held no pair: 2 x 60k never paired);
# capture 4 s from 14 s after both sessions prefill (pairs from ~pos 49k). Restores production.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r80-20261208
while [ ! -e $O/S6-DONE ]; do sleep 10; done
I="WT=/tmp/ds4-r80,DS4_IMAGE=ds4-flash-rs:tp2-r80-cand-20261208,DS4_STEP_TIMING=1"
echo "$(date -Is) session 7 start xid=$(journalctl -k -b 2>/dev/null | grep -ci xid)" >> $O/runner.log
NO_RESTORE=1 LNS_WORDS=62000 LNS_DELAY=14 LNS_DUR=4 env -u SHELLOPTS bash $O/session7.sh "L2N2:lanesns,$I,DS4_PROMPT_LANES=2,DS4_PREFILL_TIMING=1,CHECK=--off"
mv $O/SESSION-DONE $O/S7-DONE 2>/dev/null
