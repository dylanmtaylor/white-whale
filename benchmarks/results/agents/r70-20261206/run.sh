#!/bin/bash
# run.sh: r70 (candidate/r70 at f47e2b7, image ds4-flash-rs:tp2-r70-cand-20261206, flags default-off).
# Stage 0: GO, mode flag, store-signal-kernel clean -> DS4_HOP_FUSION_TP_RETURN=direct.
# Poison boots (prime + one C6 wave, DS4_DECODE_ARENA_POISON=1): PH = DS4_HC_SIDE_STREAM=1, PF = hop fusion staging,tp direct.
# Bracket (abx: cold 404k prime, C6 404k 2 rounds, C1 404k 2 rounds, 25k C6 2 waves), DS4_STEP_TIMING=1:
#   CA control / X1 HC side stream / X2 prompt buffer release / X3 hop fusion / X4 all three / CB control.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r70-20261206
W=/tmp/ds4-r70; IMG=ds4-flash-rs:tp2-r70-cand-20261206
C="WT=$W,DS4_IMAGE=$IMG,DS4_STEP_TIMING=1"; K="CHECK=--off,CHECK=--arena2,CHECK=--fs"
HF="DS4_HOP_FUSION=staging,tp,DS4_HOP_FUSION_MODE=flag,DS4_HOP_FUSION_TP_RETURN=direct"
rm -f $O/RUN-DONE
echo "$(date -Is) run start xid=$(journalctl -k -b | grep -ci xid) arms=${ARMS:-all}" >> $O/runner.log
if [ -n "${ARMS:-}" ]; then
  env -u SHELLOPTS bash $O/session.sh $ARMS
else
  env -u SHELLOPTS bash $O/session.sh \
    "PH:poison2,$C,DS4_HC_SIDE_STREAM=1,DS4_DECODE_ARENA_POISON=1,$K,CHECK=--hc,CHECK=--nohf,CHECK=--nopbr" \
    "PF:poison2,$C,$HF,DS4_DECODE_ARENA_POISON=1,$K,CHECK=--hf,CHECK=--nohc,CHECK=--nopbr" \
    "CA:abx,$C,$K,CHECK=--es,CHECK=--nohc,CHECK=--nohf,CHECK=--nopbr" \
    "X1:abx,$C,DS4_HC_SIDE_STREAM=1,$K,CHECK=--es,CHECK=--hc,CHECK=--nohf,CHECK=--nopbr" \
    "X2:abx,$C,DS4_PROMPT_BUFFER_RELEASE=1,$K,CHECK=--es,CHECK=--nohc,CHECK=--nohf,CHECK=--pbr" \
    "X3:abx,$C,$HF,$K,CHECK=--nohc,CHECK=--hf,CHECK=--nopbr" \
    "X4:abx,$C,DS4_HC_SIDE_STREAM=1,DS4_PROMPT_BUFFER_RELEASE=1,$HF,$K,CHECK=--hc,CHECK=--hf,CHECK=--pbr" \
    "CB:abx,$C,$K,CHECK=--es,CHECK=--nohc,CHECK=--nohf,CHECK=--nopbr"
fi
echo "$(date -Is) run done; xid=$(journalctl -k -b | grep -ci xid) $(docker ps --format '{{.Names}} {{.Image}}' | grep dsv41)" >> $O/runner.log
touch $O/RUN-DONE
