#!/bin/bash
# runA.sh: R3-2 one-tile dense policy (DS4_VERIFY_MX_TILES_UPTO) on ds4-flash-rs:verify-tiles-20261206 (experiment/owner-phase-kernels
# merged with main 2b1ff13). Order C (A1), X64, X48, C (A2); abx workload (cold 404k prime, C6 404k 2 rounds, C1 404k 2 rounds,
# 25k C6 2 waves), DS4_STEP_TIMING=1. ARMS= overrides the arm list.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r3-kernels-20261206
W=/tmp/ds4-owner-kernels; IMG=ds4-flash-rs:verify-tiles-20261206
C="WT=$W,DS4_IMAGE=$IMG,DS4_STEP_TIMING=1"; K="CHECK=--off,CHECK=--arena2"
rm -f $O/RUN-DONE
echo "$(date -Is) runA start xid=$(journalctl -k -b | grep -ci xid) arms=${ARMS:-all}" >> $O/runner.log
if [ -n "${ARMS:-}" ]; then
  env -u SHELLOPTS bash $O/session.sh $ARMS
else
  env -u SHELLOPTS bash $O/session.sh \
    "A1:abx,$C,$K" \
    "X64:abx,$C,DS4_VERIFY_MX_TILES_UPTO=64,$K" \
    "X48:abx,$C,DS4_VERIFY_MX_TILES_UPTO=48,$K" \
    "A2:abx,$C,$K"
fi
echo "$(date -Is) runA done; xid=$(journalctl -k -b | grep -ci xid) $(docker ps --format '{{.Names}} {{.Image}}' | grep dsv41)" >> $O/runner.log
touch $O/RUN-DONE
