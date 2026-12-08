#!/bin/bash
# r77 step 4a: one COLD boot of the candidate (CC) with the r76 cold driver (kind abx: cold 404k prime, C6 404k x2,
# C1 x2, 25k x2), production env + DS4_STEP_TIMING=1 DS4_MOE_STATS=0, fresh prefix tier, GPU cores, hang watchdog.
# Production stays down afterwards (DS4_RESTORE_CMD=true): the warm bracket follows; it is restored at the end of r77.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r77-20261207
echo "$(date -Is) CC start xid=$(journalctl -k -b 2>/dev/null | grep -ci xid)" >> $O/runner.log
DS4_RESTORE_CMD=true env -u SHELLOPTS bash $O/session.sh \
  "CC:abx,WT=/tmp/ds4-r77,DS4_IMAGE=ds4-flash-rs:tp2-r77-cand-20261207,DS4_STEP_TIMING=1,CHECK=--off,CHECK=--arena2"
mv $O/SESSION-DONE $O/CC-SESSION-DONE
