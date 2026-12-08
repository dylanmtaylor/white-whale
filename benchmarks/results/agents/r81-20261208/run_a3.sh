#!/bin/bash
# r81 (A, reproduction attempts with r80's settings): every r80 arm that hit the needle OOM ran DS4_PREFILL_TIMING=1 beside
# DS4_STEP_TIMING=1 (r79's arms and r81's AC1 / AC2 / AHC did not). Production image, kind oom, plus ARGS (e.g.
# DS4_MOE_HEADROOM_MIB=0). usage: LABEL=AP1 [ARGS=...] run_a3.sh
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r81-20261208
C="WT=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine,DS4_IMAGE=${IMG:-ds4-flash-rs:tp2-r79-20261208},DS4_STEP_TIMING=1,DS4_PREFILL_TIMING=1${ARGS:+,$ARGS}"
K="CHECK=--off,CHECK=--arena2"
echo "$(date -Is) A3 session start $LABEL $C xid=$(journalctl -k -b 2>/dev/null | grep -ci xid)" >> $O/runner.log
NO_RESTORE=${NO_RESTORE:-1} env -u SHELLOPTS bash $O/session.sh "$LABEL:oom,$C,$K,CHECK=${CHK:---allow-oom}"
mv $O/SESSION-DONE $O/A3-$LABEL-DONE 2>/dev/null
