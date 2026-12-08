#!/bin/bash
# r81 (A, pressure): the oom flow did not reproduce at the production headroom (AC1 / AC2). Same kind oom with
# DS4_MOE_HEADROOM_MIB=${HR:-256} for both images: AHC (production image, --allow-oom) then AHX (candidate, --scratch).
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r81-20261208
HR=${HR:-256}; S=${SUF:-}
C="WT=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine,DS4_IMAGE=ds4-flash-rs:tp2-r79-20261208,DS4_STEP_TIMING=1,DS4_MOE_HEADROOM_MIB=$HR"
X="WT=/tmp/ds4-r81,DS4_IMAGE=ds4-flash-rs:tp2-r81-cand-20261208,DS4_STEP_TIMING=1,DS4_MOE_HEADROOM_MIB=$HR"
K="CHECK=--off,CHECK=--arena2"
echo "$(date -Is) A2 session start HR=$HR xid=$(journalctl -k -b 2>/dev/null | grep -ci xid)" >> $O/runner.log
args=()
[ "${ONLY:-}" != X ] && args+=("AHC$S:oom,$C,$K,CHECK=--allow-oom")
[ "${ONLY:-}" != C ] && args+=("AHX$S:oom,$X,$K,CHECK=--scratch")
NO_RESTORE=${NO_RESTORE:-1} env -u SHELLOPTS bash $O/session.sh "${args[@]}"
mv $O/SESSION-DONE $O/A2$S-DONE 2>/dev/null
