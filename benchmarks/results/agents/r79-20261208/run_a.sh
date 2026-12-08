#!/bin/bash
# r79 (A): cold bracket C / X / C for DS4_CUBLAS_WORKSPACE_MIB=32 against production (8), r77 cold driver kind abx plus the
# 100k needle hash probe on the same boot (kind abxn). Production image tp2-r77-20261207, production.env of the main
# checkout (66b49bd) + DS4_STEP_TIMING=1 DS4_MOE_STATS=0, fresh prefix tier, cores, watchdog. check.py gates every arm
# (prime / C6 / C1 / 25k / needle hashes, --off, --arena2). Production restored at the end (model-cli switch).
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r79-20261208
C="WT=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine,DS4_IMAGE=ds4-flash-rs:tp2-r77-20261207,DS4_STEP_TIMING=1"
K="CHECK=--off,CHECK=--arena2"
echo "$(date -Is) A session start xid=$(journalctl -k -b 2>/dev/null | grep -ci xid)" >> $O/runner.log
# AC1 ran first in a session of its own (00:05-00:16; the session stopped on its needle check, which expects the r68c
# class: the 8 MiB controls give the r77 class, so controls now check with --needle-r77). This continues with AX, AC2.
env -u SHELLOPTS bash $O/session.sh \
  "AX:abxn,$C,DS4_CUBLAS_WORKSPACE_MIB=32,$K" \
  "AC2:abxn,$C,$K,CHECK=--needle-r77"
mv $O/SESSION-DONE $O/A-DONE
