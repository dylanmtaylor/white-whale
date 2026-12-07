#!/bin/bash
# run.sh: r72 (experiment/hop-fusion-direct-staging at 3a243b6, image ds4-flash-rs:tp2-r72-cand-20261206; production.env of
# the worktree = r71 production: staging,tp,collect, flag, direct TP return, HC side stream, prompt release, arena v2, ...).
# Poison boot (prime + one C6 wave, DS4_DECODE_ARENA_POISON=1): PF = production + STAGING=direct + TP_INPUT=direct.
# Bracket (abx: cold 404k prime, C6 404k 2 rounds, C1 404k 2 rounds, 25k C6 2 waves), DS4_STEP_TIMING=1:
#   C control / X1 DS4_HOP_FUSION_STAGING=direct / X2 X1 + DS4_HOP_FUSION_TP_INPUT=direct /
#   X3 X2 + DS4_HOP_FUSION_STAGING_X_ROWS=16 (only if X1/X2 regress C6 forward; pick-x3.py) / D control.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r72-20261206
W=/tmp/ds4-direct-staging; IMG=ds4-flash-rs:tp2-r72-cand-20261206
C="WT=$W,DS4_IMAGE=$IMG,DS4_STEP_TIMING=1"
K="CHECK=--off,CHECK=--arena2,CHECK=--fs,CHECK=--hc,CHECK=--hf,CHECK=--pbr,CHECK=--hfc,CHECK=--hfcmode:push,CHECK=--rows:48"
SD="DS4_HOP_FUSION_STAGING=direct"; TI="DS4_HOP_FUSION_TP_INPUT=direct"
export X3_TEMPLATE="X3:abx,$C,$SD,$TI,DS4_HOP_FUSION_STAGING_X_ROWS=16,$K,CHECK=--sdcap,CHECK=--tpi"
rm -f $O/RUN-DONE
echo "$(date -Is) run start xid=$(journalctl -k -b | grep -ci xid) arms=${ARMS:-all}" >> $O/runner.log
if [ -n "${ARMS:-}" ]; then
  env -u SHELLOPTS bash $O/session.sh $ARMS
else
  env -u SHELLOPTS bash $O/session.sh \
    "PF:poison2,$C,$SD,$TI,DS4_DECODE_ARENA_POISON=1,$K,CHECK=--sd,CHECK=--tpi" \
    "C:abx,$C,$K,CHECK=--nosd,CHECK=--notpi" \
    "X1:abx,$C,$SD,$K,CHECK=--sd,CHECK=--notpi" \
    "X2:abx,$C,$SD,$TI,$K,CHECK=--sd,CHECK=--tpi" \
    "@$O/X3.spec" \
    "D:abx,$C,$K,CHECK=--nosd,CHECK=--notpi"
fi
echo "$(date -Is) run done; xid=$(journalctl -k -b | grep -ci xid) $(docker ps --format '{{.Names}} {{.Image}}' | grep dsv41)" >> $O/runner.log
touch $O/RUN-DONE
