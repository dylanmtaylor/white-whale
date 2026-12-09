#!/bin/bash
# r82 (A): candidate image tp2-r82-cand-20261208 (candidate/r82 19c0529: prompt indexer v2 + owner rebalance, default off).
# CC  = production-equivalence control, flags unset (DS4_STEP_TIMING=1 only, as the r81 A arms): kind full (prime, C6 404k x2,
#       C1 x2, 25k x2, 100k needle, single cold prompts 60k / 196k / 505k x2, essays) + CCM probe boot (starvation x2, agents x2).
# Cold bracket, every arm DS4_STEP_TIMING=1 DS4_PREFILL_TIMING=1 DS4_PROMPT_ORDER=rr, kind full:
#   C1 / X1 DS4_PROMPT_INDEX_V2=2 / X2 DS4_PROMPT_PEER_WORK=1 / X3 DS4_PREFIX_STORE_ASYNC=1 / X4 DS4_ENGRAM_RETURN_SLICED=1 /
#   C2 (+ essays, + C2M probe boot). Not restored (session B follows).
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r82-20261208
I="WT=/tmp/ds4-r82,DS4_IMAGE=ds4-flash-rs:tp2-r82-cand-20261208,DS4_STEP_TIMING=1"
B="$I,DS4_PREFILL_TIMING=1,DS4_PROMPT_ORDER=rr"
K="CHECK=--off,CHECK=--arena2,CHECK=--scratch"
echo "$(date -Is) A session start xid=$(journalctl -k -b 2>/dev/null | grep -ci xid)" >> $O/runner.log
NO_RESTORE=${NO_RESTORE:-1} env -u SHELLOPTS bash $O/session.sh \
  "CC:full,$I,ESSAY=1,$K" \
  "CCM:mixed,$I,AGENTS=1,CHECK=--off" \
  "C1:full,$B,$K" \
  "X1:full,$B,DS4_PROMPT_INDEX_V2=2,$K" \
  "X2:full,$B,DS4_PROMPT_PEER_WORK=1,$K" \
  "X3:full,$B,DS4_PREFIX_STORE_ASYNC=1,$K" \
  "X4:full,$B,DS4_ENGRAM_RETURN_SLICED=1,$K" \
  "C2:full,$B,ESSAY=1,$K" \
  "C2M:mixed,$B,AGENTS=1,CHECK=--off"
mv $O/SESSION-DONE $O/A-DONE 2>/dev/null
