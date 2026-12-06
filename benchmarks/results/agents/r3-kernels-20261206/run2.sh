#!/bin/bash
# run2.sh: session 2. Light nsys gates (core dumps off): GX3 (R3-4 X arm), GX64 (R3-2 X64 arm); R3-4 promotion checks: essays
# EB (control, multirow image flag off) and EX3 (DS4_DECODE_INDEX_MMA=3), 400k needles NX3; Part C on the production image:
# P1, CT3 (DS4_CONFIDENCE_THRESHOLD=0.3), P2, C6 404k + 25k only (NOC1=1). ARMS= overrides.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r3-kernels-20261206
CA="WT=/tmp/ds4-owner-kernels,DS4_IMAGE=ds4-flash-rs:verify-tiles-20261206,DS4_STEP_TIMING=1"
CB="WT=/tmp/ds4-multirow-scorer,DS4_IMAGE=ds4-flash-rs:multirow-scorer-20261206,DS4_STEP_TIMING=1"
CP="WT=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine,DS4_IMAGE=ds4-flash-rs:tp2-r68c-20261205,DS4_STEP_TIMING=1"
K="CHECK=--off,CHECK=--arena2"
rm -f $O/RUN-DONE
echo "$(date -Is) run2 start xid=$(journalctl -k -b | grep -ci xid) arms=${ARMS:-all}" >> $O/runner.log
if [ -n "${ARMS:-}" ]; then
  env -u SHELLOPTS bash $O/session.sh $ARMS
else
  env -u SHELLOPTS bash $O/session.sh \
    "GX3:gate,$CB,DS4_DECODE_INDEX_MMA=3,$K" "GX64:gate,$CA,DS4_VERIFY_MX_TILES_UPTO=64,$K" \
    "EB:essay,$CB,$K" "EX3:essay,$CB,DS4_DECODE_INDEX_MMA=3,$K" "NX3:needle,$CB,DS4_DECODE_INDEX_MMA=3,$K" \
    "P1:abx,$CP,NOC1=1,$K" "CT3:abx,$CP,NOC1=1,DS4_CONFIDENCE_THRESHOLD=0.3,$K" "P2:abx,$CP,NOC1=1,$K"
fi
echo "$(date -Is) run2 done; xid=$(journalctl -k -b | grep -ci xid) $(docker ps --format '{{.Names}} {{.Image}}' | grep dsv41)" >> $O/runner.log
touch $O/RUN-DONE
