#!/bin/bash
# r77 step 7: cold light-nsys gates (kind gate: DS4_NVTX=1, nsys-light.yml, cold 404k prime, 6 s C6 + 2.5 s C1 + 3 s 25k
# captures to /tmp/r77/nsys) for the warm-bracket winners: X2 DS4_INDEX_SCORE_EPILOGUE=2 (indexer score family),
# X4 DS4_HEAD_TOKEN_TILES=8 (tail head + drafter mx_project), X7 DS4_STABLE_DOT_WS_R=8/_TB=4 (router + HC stable_dot),
# bracketed by GC / GCC. Production stays down (DS4_RESTORE_CMD=true): the cold XP bracket follows.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r77-20261207
C="WT=/tmp/ds4-r77,DS4_IMAGE=ds4-flash-rs:tp2-r77-cand-20261207,DS4_STEP_TIMING=1"
K="CHECK=--off,CHECK=--arena2"
echo "$(date -Is) gate session start xid=$(journalctl -k -b 2>/dev/null | grep -ci xid)" >> $O/runner.log
DS4_RESTORE_CMD=true env -u SHELLOPTS bash $O/session.sh \
  "GC:gate,$C,$K" \
  "GX2:gate,$C,DS4_INDEX_SCORE_EPILOGUE=2,$K" \
  "GX4:gate,$C,DS4_HEAD_TOKEN_TILES=8,$K" \
  "GX7:gate,$C,DS4_STABLE_DOT_WS_R=8,DS4_STABLE_DOT_WS_TB=4,$K" \
  "GCC:gate,$C,$K"
mv $O/SESSION-DONE $O/GATES-DONE
