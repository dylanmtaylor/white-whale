#!/bin/bash
# r81 (B, second session): XNP = X1 with DS4_PREFIX_PENDING_PIN=0 (kind abxn: isolates the pins on the first C6 wave),
# then BX2M / BC3M = the agents probe v2 (64 output tokens, overlap classification; BC1M ran v1) bracketed by BC2M / BC3M.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r81-20261208
I="WT=/tmp/ds4-r81,DS4_IMAGE=ds4-flash-rs:tp2-r81-cand-20261208,DS4_STEP_TIMING=1,DS4_PREFILL_TIMING=1"
K="CHECK=--off,CHECK=--arena2,CHECK=--scratch"
R="DS4_PROMPT_ORDER=rr"; A="DS4_PROMPT_ORDER=arrival:short=16384"
echo "$(date -Is) B2 session start xid=$(journalctl -k -b 2>/dev/null | grep -ci xid)" >> $O/runner.log
NO_RESTORE=${NO_RESTORE:-1} env -u SHELLOPTS bash $O/session.sh \
  "BXNP:abxn,$I,$A,DS4_PREFIX_PENDING_PIN=0,$K" \
  "BX2M:mixed,$I,$A,AGENTS=1,CHECK=--off" \
  "BC3M:mixed,$I,$R,AGENTS=1,CHECK=--off"
mv $O/SESSION-DONE $O/B2-DONE 2>/dev/null
