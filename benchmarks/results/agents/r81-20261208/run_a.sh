#!/bin/bash
# r81 (A): prefill scratch evict-and-retry. Cold C / X / C, kind oom = abxn (prime, C6 404k x2, C1 x2, 25k x2, 100k needle
# seed 3901) + three more cold 100k needle rounds (seeds 3902-3904) + one 400 and one 401 request. C = production image
# tp2-r79-20261208 with the main checkout's production.env (the reproduction arms: --allow-oom), X = candidate image
# tp2-r81-cand-20261208 (flags unset; --scratch). DS4_STEP_TIMING=1, fresh prefix tier, cores, watchdog. Production is not
# restored here (NO_RESTORE=1; session B or the final restore follows).
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r81-20261208
C="WT=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine,DS4_IMAGE=ds4-flash-rs:tp2-r79-20261208,DS4_STEP_TIMING=1"
X="WT=/tmp/ds4-r81,DS4_IMAGE=ds4-flash-rs:tp2-r81-cand-20261208,DS4_STEP_TIMING=1"
K="CHECK=--off,CHECK=--arena2"
echo "$(date -Is) A session start xid=$(journalctl -k -b 2>/dev/null | grep -ci xid)" >> $O/runner.log
NO_RESTORE=${NO_RESTORE:-1} env -u SHELLOPTS bash $O/session.sh \
  "AC1:oom,$C,$K,CHECK=--allow-oom" \
  "AX1:oom,$X,$K,CHECK=--scratch" \
  "AC2:oom,$C,$K,CHECK=--allow-oom"
mv $O/SESSION-DONE $O/A-DONE 2>/dev/null
