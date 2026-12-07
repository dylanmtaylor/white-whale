#!/bin/bash
# run-screen.sh: R4-6 C1 head-split screen (separate mini-session, image ds4-flash-rs:tp2-r70-cand-20261206).
# Arena OFF in all three arms (arena v2 refuses DS4_DECODE_TP): SA (DS4_DECODE_ARENA=0) / XS (+ DS4_DECODE_TP=1) / SB.
# abx: cold 404k prime, C6 404k 2 rounds, C1 404k 2 rounds (primary), 25k C6 2 waves. Pass = C1 step >= 0.7 ms below both
# arena-off controls AND identical rows[*].sha256. A screen, never promoted.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r70-20261206
W=/tmp/ds4-r70; IMG=ds4-flash-rs:tp2-r70-cand-20261206
C="WT=$W,DS4_IMAGE=$IMG,DS4_STEP_TIMING=1,DS4_DECODE_ARENA=0"; K="CHECK=--off,CHECK=--fs,CHECK=--es,CHECK=--nohc,CHECK=--nohf,CHECK=--nopbr"
rm -f $O/SCREEN-DONE
echo "$(date -Is) screen start xid=$(journalctl -k -b | grep -ci xid)" >> $O/runner.log
env -u SHELLOPTS bash $O/session.sh \
  "SA:abx,$C,$K" \
  "XS:abx,$C,DS4_DECODE_TP=1,$K" \
  "SB:abx,$C,$K"
echo "$(date -Is) screen done; xid=$(journalctl -k -b | grep -ci xid) $(docker ps --format '{{.Names}} {{.Image}}' | grep dsv41)" >> $O/runner.log
touch $O/SCREEN-DONE
