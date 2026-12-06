#!/bin/bash
# run.sh: R3-4a DS4_SPEC_K_SOLO bracket on one image (branch default-off, so C and X share it): A1, X9 (DS4_SPEC_K_SOLO=9), A2.
# Every arm: abx workload (cold 404k prime, C6 404k 2 rounds, C1 404k 2 rounds, 25k C6 2 waves), DS4_STEP_TIMING=1.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r3-spec-k-solo-20261206
W=/tmp/ds4-spec-k; IMG=ds4-flash-rs:tp2-r68d-spec-20261206
C="WT=$W,DS4_IMAGE=$IMG,DS4_STEP_TIMING=1"; K="CHECK=--off,CHECK=--arena2"
rm -f $O/RUN-DONE
echo "$(date -Is) run start xid=$(journalctl -k -b | grep -ci xid) arms=${ARMS:-all}" >> $O/runner.log
if [ -n "${ARMS:-}" ]; then
  env -u SHELLOPTS bash $O/session.sh $ARMS
else
  env -u SHELLOPTS bash $O/session.sh \
    "A1:abx,$C,$K" \
    "X9:abx,$C,DS4_SPEC_K_SOLO=9,$K" \
    "A2:abx,$C,$K"
fi
echo "$(date -Is) run done; xid=$(journalctl -k -b | grep -ci xid) $(docker ps --format '{{.Names}} {{.Image}}' | grep dsv41)" >> $O/runner.log
touch $O/RUN-DONE
