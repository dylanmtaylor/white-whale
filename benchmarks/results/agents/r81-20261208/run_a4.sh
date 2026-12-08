#!/bin/bash
# r81 (A, forced pressure): kind hog (a 100k needle, then a VRAM hog on GPUs 1 and 2 leaving HOG_KEEP MiB, then the next
# 100k needle under it; seeds 3901 / 3902). usage: LABEL=.. IMG=.. WT=.. [HOG_KEEP=200] [CHK=--allow-oom|--scratch] run_a4.sh
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r81-20261208
C="WT=$WT,DS4_IMAGE=$IMG,DS4_STEP_TIMING=1${ARGS:+,$ARGS}"
echo "$(date -Is) A4 session start $LABEL $C keep=${HOG_KEEP:-200} xid=$(journalctl -k -b 2>/dev/null | grep -ci xid)" >> $O/runner.log
NO_RESTORE=${NO_RESTORE:-1} HOG_KEEP=${HOG_KEEP:-200} env -u SHELLOPTS bash $O/session.sh "$LABEL:hog,$C,CHECK=--off"
mv $O/SESSION-DONE $O/A4-$LABEL-DONE 2>/dev/null
