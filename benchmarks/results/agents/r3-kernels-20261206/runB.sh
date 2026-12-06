#!/bin/bash
# runB.sh: R3-4 multi-row indexer scorer (DS4_DECODE_INDEX_MMA=3) on ds4-flash-rs:multirow-scorer-20261206 (experiment/multirow-index-scorer
# merged with main 2b1ff13). Order C (B1), X3, C (B2); abx workload (cold 404k prime, C6 404k 2 rounds, C1 404k 2 rounds,
# 25k C6 2 waves), DS4_STEP_TIMING=1. ARMS= overrides the arm list.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r3-kernels-20261206
W=/tmp/ds4-multirow-scorer; IMG=ds4-flash-rs:multirow-scorer-20261206
C="WT=$W,DS4_IMAGE=$IMG,DS4_STEP_TIMING=1"; K="CHECK=--off,CHECK=--arena2"
rm -f $O/RUN-DONE
echo "$(date -Is) runB start xid=$(journalctl -k -b | grep -ci xid) arms=${ARMS:-all}" >> $O/runner.log
if [ -n "${ARMS:-}" ]; then
  env -u SHELLOPTS bash $O/session.sh $ARMS
else
  env -u SHELLOPTS bash $O/session.sh \
    "B1:abx,$C,$K" \
    "X3:abx,$C,DS4_DECODE_INDEX_MMA=3,$K" \
    "B2:abx,$C,$K"
fi
echo "$(date -Is) runB done; xid=$(journalctl -k -b | grep -ci xid) $(docker ps --format '{{.Names}} {{.Image}}' | grep dsv41)" >> $O/runner.log
touch $O/RUN-DONE
