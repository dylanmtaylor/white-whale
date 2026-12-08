#!/bin/bash
# r76 step 3: V0 verify boot, then the bracket P1 / C1 / X1 / X2 / X3 / X4 / X5 / X5b / C2 / P2, kind abx (prime, C6 404k x2,
# C1 404k x2, 25k x2), production env + DS4_STEP_TIMING=1 DS4_MOE_STATS=0, fresh prefix tier, GPU core dumps + user core
# pipe, hang watchdog. P = production image tp2-r75-20261207; C/X/V = candidate tp2-r76-cand-20261207 (eager side contexts
# + untracked hook default-on). X5b is in the session up front: with DS4_INDEX_SELECT_BATCH_MIB=256 any group above the
# arena's 64 MiB slice limit takes the pooled path (Fit::Oversize, src/runtime.rs), so X5b raises the slice limit and cap.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r76-20261207
W=WT=/tmp/ds4-r76
C="$W,DS4_IMAGE=ds4-flash-rs:tp2-r76-cand-20261207,DS4_STEP_TIMING=1"
P="$W,DS4_IMAGE=ds4-flash-rs:tp2-r75-20261207,DS4_STEP_TIMING=1"
K="CHECK=--off,CHECK=--arena2"
echo "$(date -Is) bracket session start xid=$(journalctl -k -b 2>/dev/null | grep -ci xid)" >> $O/runner.log
env -u SHELLOPTS bash $O/session.sh \
  "V0:abx,$C,DS4_MEMINFO_CACHE_VERIFY=1,$K" \
  "P1:abx,$P,$K" \
  "C1:abx,$C,$K" \
  "X1:abx,$C,DS4_CONFIDENCE_POLICY=survival:0.25/fixed:0.5,$K" \
  "X2:abx,$C,DS4_CONFIDENCE_POLICY=fixed:0.4+survival:0.2/fixed:0.5+survival:0.2,$K" \
  "X3:abx,$C,DS4_CONFIDENCE_POLICY=fixed:0.55,$K" \
  "X4:abx,$C,DS4_CUBLAS_WORKSPACE_MIB=8,$K" \
  "X5:abx,$C,DS4_INDEX_SELECT_BATCH_MIB=256,$K" \
  "X5b:abx,$C,DS4_INDEX_SELECT_BATCH_MIB=256,DS4_DECODE_ARENA_MIB=256,DS4_DECODE_ARENA_MAX_SLICE_MIB=256,$K" \
  "C2:abx,$C,$K" \
  "P2:abx,$P,$K"
mv $O/SESSION-DONE $O/BRACKET-DONE
