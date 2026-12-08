#!/bin/bash
# r80 session 8 (after session 7): DS4_PROMPT_ORDER starvation probe (mixed_short.py: long cold 196k prompt, short cold
# ~5k prompt 4 s later; two samples per boot): MR (rr = flags unset) / MA (arrival). Restores production.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r80-20261208
while [ ! -e $O/S7-DONE ]; do sleep 10; done
I="WT=/tmp/ds4-r80,DS4_IMAGE=ds4-flash-rs:tp2-r80-cand-20261208,DS4_STEP_TIMING=1,DS4_PREFILL_TIMING=1"
echo "$(date -Is) session 8 start xid=$(journalctl -k -b 2>/dev/null | grep -ci xid)" >> $O/runner.log
env -u SHELLOPTS bash $O/session8.sh "MR:mixed,$I,CHECK=--off" "MA:mixed,$I,DS4_PROMPT_ORDER=arrival,CHECK=--off"
mv $O/SESSION-DONE $O/S8-DONE 2>/dev/null
