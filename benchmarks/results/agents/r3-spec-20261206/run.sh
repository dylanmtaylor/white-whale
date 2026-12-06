#!/bin/bash
# run.sh: R3-1 speculation settings on the production image (C1 404k gap). Arms, controls bracketing, one variable each:
# A1, K9 (DS4_SPEC_K=9), A2, K11 (DS4_SPEC_K=11), CT3 (DS4_CONFIDENCE_THRESHOLD=0.3), A3, AD (DS4_ADAPTIVE_DRAFT_BUDGET=1), A4.
# Every arm: abx workload (cold 404k prime, C6 404k 2 rounds, C1 404k 2 rounds, 25k C6 2 waves), DS4_STEP_TIMING=1.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r3-spec-20261206
W=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine; IMG=ds4-flash-rs:tp2-r68c-20261205
C="WT=$W,DS4_IMAGE=$IMG,DS4_STEP_TIMING=1"; K="CHECK=--off,CHECK=--arena2"
rm -f $O/RUN-DONE
echo "$(date -Is) run start xid=$(journalctl -k -b | grep -ci xid) arms=${ARMS:-all}" >> $O/runner.log
if [ -n "${ARMS:-}" ]; then
  env -u SHELLOPTS bash $O/session.sh $ARMS
else
  env -u SHELLOPTS bash $O/session.sh \
    "A1:abx,$C,$K" \
    "K9:abx,$C,DS4_SPEC_K=9,$K" \
    "A2:abx,$C,$K" \
    "K11:abx,$C,DS4_SPEC_K=11,$K" \
    "CT3:abx,$C,DS4_CONFIDENCE_THRESHOLD=0.3,$K" \
    "A3:abx,$C,$K" \
    "AD:abx,$C,DS4_ADAPTIVE_DRAFT_BUDGET=1,$K" \
    "A4:abx,$C,$K"
fi
echo "$(date -Is) run done; xid=$(journalctl -k -b | grep -ci xid) $(docker ps --format '{{.Names}} {{.Image}}' | grep dsv41)" >> $O/runner.log
touch $O/RUN-DONE
