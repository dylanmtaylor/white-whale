#!/bin/bash
# r77 (coordinator addition): cold bracket for the combined confidence-gate policy (boot-only flag), r76 cold driver
# kind abx (cold 404k prime, C6 404k x2, C1 x2, 25k x2), DS4_STEP_TIMING=1 DS4_MOE_STATS=0, fresh prefix tier, cores,
# watchdog. Controls run on the env that becomes production in r77 (production.env + the kernel winners
# DS4_INDEX_SCORE_EPILOGUE=2 DS4_HEAD_TOKEN_TILES=8 DS4_STABLE_DOT_WS_R=8 DS4_STABLE_DOT_WS_TB=4), so the comparison
# is like for like. XP = X2's solo side (production since r76) + X3's stricter multi side (fixed:0.55).
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r77-20261207
C="WT=/tmp/ds4-r77,DS4_IMAGE=ds4-flash-rs:tp2-r77-cand-20261207,DS4_STEP_TIMING=1,DS4_INDEX_SCORE_EPILOGUE=2,DS4_HEAD_TOKEN_TILES=8,DS4_STABLE_DOT_WS_R=8,DS4_STABLE_DOT_WS_TB=4"
K="CHECK=--off,CHECK=--arena2"
echo "$(date -Is) XP session start xid=$(journalctl -k -b 2>/dev/null | grep -ci xid)" >> $O/runner.log
DS4_RESTORE_CMD=true env -u SHELLOPTS bash $O/session.sh \
  "CP1:abx,$C,$K" \
  "XP:abx,$C,DS4_CONFIDENCE_POLICY=fixed:0.4+survival:0.2/fixed:0.55+survival:0.2,$K" \
  "CP2:abx,$C,$K"
mv $O/SESSION-DONE $O/XP-DONE
