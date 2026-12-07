#!/bin/bash
# run.sh: r71 (experiment/hop-fusion-collect at 0858e70, image ds4-flash-rs:tp2-r71-cand-20261206; production.env of the
# worktree = r70 production: HC side stream, prompt buffer release, hop fusion staging,tp flag/direct).
# Poison boots (prime + one C6 wave, DS4_DECODE_ARENA_POISON=1): PA = all production flags together, PC = + collect (push),
#   PD = + collect direct.
# Bracket (abx: cold 404k prime, C6 404k 2 rounds, C1 404k 2 rounds, 25k C6 2 waves), DS4_STEP_TIMING=1:
#   C control / X1 collect push / X2 collect direct / X3 DS4_HOP_FUSION_ROWS=128 (no collect) / X4 best of X1,X2 + ROWS=128
#   (pick-x4.py, chosen when X4 is reached) / D control.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r71-20261206
W=/tmp/ds4-hop-collect; IMG=ds4-flash-rs:tp2-r71-cand-20261206
C="WT=$W,DS4_IMAGE=$IMG,DS4_STEP_TIMING=1"; K="CHECK=--off,CHECK=--arena2,CHECK=--fs,CHECK=--hc,CHECK=--hf,CHECK=--pbr"
HC="DS4_HOP_FUSION=staging,tp,collect"
export X4_TEMPLATE="X4:abx,$C,$HC{MODE},DS4_HOP_FUSION_ROWS=128,$K,CHECK=--hfc,CHECK=--rows:128"
rm -f $O/RUN-DONE
echo "$(date -Is) run start xid=$(journalctl -k -b | grep -ci xid) arms=${ARMS:-all}" >> $O/runner.log
if [ -n "${ARMS:-}" ]; then
  env -u SHELLOPTS bash $O/session.sh $ARMS
else
  env -u SHELLOPTS bash $O/session.sh \
    "PA:poison2,$C,DS4_DECODE_ARENA_POISON=1,$K,CHECK=--nohfc,CHECK=--rows:48" \
    "PC:poison2,$C,$HC,DS4_DECODE_ARENA_POISON=1,$K,CHECK=--hfc,CHECK=--hfcmode:push" \
    "PD:poison2,$C,$HC,DS4_HOP_FUSION_COLLECT=direct,DS4_DECODE_ARENA_POISON=1,$K,CHECK=--hfc,CHECK=--hfcmode:direct" \
    "C:abx,$C,$K,CHECK=--nohfc,CHECK=--rows:48" \
    "X1:abx,$C,$HC,$K,CHECK=--hfc,CHECK=--hfcmode:push,CHECK=--rows:48" \
    "X2:abx,$C,$HC,DS4_HOP_FUSION_COLLECT=direct,$K,CHECK=--hfc,CHECK=--hfcmode:direct,CHECK=--rows:48" \
    "X3:abx,$C,DS4_HOP_FUSION_ROWS=128,$K,CHECK=--nohfc,CHECK=--rows:128" \
    "@$O/X4.spec" \
    "D:abx,$C,$K,CHECK=--nohfc,CHECK=--rows:48"
fi
echo "$(date -Is) run done; xid=$(journalctl -k -b | grep -ci xid) $(docker ps --format '{{.Names}} {{.Image}}' | grep dsv41)" >> $O/runner.log
touch $O/RUN-DONE
