#!/bin/bash
# r82 (B2), after B1: X6 = the winners combined (DS4_PROMPT_INDEX_V2=$IDX (mode from X1 vs X1b) + DS4_PROMPT_PEER_WORK=1 +
# DS4_PREFIX_STORE_ASYNC=1 + DS4_ENGRAM_RETURN_SLICED=1), kind full + essays + X6M probe boot; then C3 (rr, full + essays)
# + C3M probe boot (the right control of the bracket). usage: IDX=1|2 run_b2.sh. Not restored (session N follows).
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r82-20261208
: "${IDX:?IDX=1|2}"
I="WT=/tmp/ds4-r82,DS4_IMAGE=ds4-flash-rs:tp2-r82-cand-20261208,DS4_STEP_TIMING=1,DS4_PREFILL_TIMING=1"
B="$I,DS4_PROMPT_ORDER=rr"
K="CHECK=--off,CHECK=--arena2,CHECK=--scratch"
W="DS4_PROMPT_INDEX_V2=$IDX,DS4_PROMPT_PEER_WORK=1,DS4_PREFIX_STORE_ASYNC=1,DS4_ENGRAM_RETURN_SLICED=1"
echo "$(date -Is) B2 session start IDX=$IDX xid=$(journalctl -k -b 2>/dev/null | grep -ci xid)" >> $O/runner.log
NO_RESTORE=${NO_RESTORE:-1} env -u SHELLOPTS bash $O/session.sh \
  "X6:full,$B,$W,ESSAY=1,$K" \
  "X6M:mixed,$B,$W,AGENTS=1,CHECK=--off" \
  "C3:full,$B,ESSAY=1,$K" \
  "C3M:mixed,$B,AGENTS=1,CHECK=--off"
mv $O/SESSION-DONE $O/B2-DONE 2>/dev/null
