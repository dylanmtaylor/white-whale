#!/bin/bash
# run.sh: r69 (candidate/r69 at 9cc88cf, image ds4-flash-rs:tp2-r69-cand-20261206, flags default-off).
# Poison boots (prime + one C6 wave, DS4_DECODE_ARENA_POISON=1): PE = DS4_EARLY_STAGING=1, PF = DS4_FETCH_SPLIT=1.
# Bracket (abx: cold 404k prime, C6 404k 2 rounds, C1 404k 2 rounds, 25k C6 2 waves), DS4_STEP_TIMING=1:
#   CA control / X1 DS4_EARLY_STAGING=1 / X2 DS4_FETCH_SPLIT=1 / X3 both / CB control.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r69-20261206
W=/tmp/ds4-r69; IMG=ds4-flash-rs:tp2-r69-cand-20261206
C="WT=$W,DS4_IMAGE=$IMG,DS4_STEP_TIMING=1"; K="CHECK=--off,CHECK=--arena2"
rm -f $O/RUN-DONE
echo "$(date -Is) run start xid=$(journalctl -k -b | grep -ci xid) arms=${ARMS:-all}" >> $O/runner.log
if [ -n "${ARMS:-}" ]; then
  env -u SHELLOPTS bash $O/session.sh $ARMS
else
  env -u SHELLOPTS bash $O/session.sh \
    "PE:poison2,$C,DS4_EARLY_STAGING=1,DS4_DECODE_ARENA_POISON=1,$K,CHECK=--es,CHECK=--nofs" \
    "PF:poison2,$C,DS4_FETCH_SPLIT=1,DS4_DECODE_ARENA_POISON=1,$K,CHECK=--noes,CHECK=--fs" \
    "CA:abx,$C,$K,CHECK=--noes,CHECK=--nofs" \
    "X1:abx,$C,DS4_EARLY_STAGING=1,$K,CHECK=--es,CHECK=--nofs" \
    "X2:abx,$C,DS4_FETCH_SPLIT=1,$K,CHECK=--noes,CHECK=--fs" \
    "X3:abx,$C,DS4_EARLY_STAGING=1,DS4_FETCH_SPLIT=1,$K,CHECK=--es,CHECK=--fs" \
    "CB:abx,$C,$K,CHECK=--noes,CHECK=--nofs"
fi
echo "$(date -Is) run done; xid=$(journalctl -k -b | grep -ci xid) $(docker ps --format '{{.Names}} {{.Image}}' | grep dsv41)" >> $O/runner.log
touch $O/RUN-DONE
