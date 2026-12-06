#!/bin/bash
# run.sh: R3-2 then R3-4 in one session (production restored once at the end). Arms (abx, DS4_STEP_TIMING=1):
#   R3-2 on ds4-flash-rs:verify-tiles-20261206 (WT /tmp/ds4-owner-kernels): A1, X64 (DS4_VERIFY_MX_TILES_UPTO=64), X48 (=48), A2
#   R3-4 on ds4-flash-rs:multirow-scorer-20261206 (WT /tmp/ds4-multirow-scorer): B1, X3 (DS4_DECODE_INDEX_MMA=3), B2
# runA.sh / runB.sh run either half alone. ARMS= overrides.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r3-kernels-20261206
CA="WT=/tmp/ds4-owner-kernels,DS4_IMAGE=ds4-flash-rs:verify-tiles-20261206,DS4_STEP_TIMING=1"
CB="WT=/tmp/ds4-multirow-scorer,DS4_IMAGE=ds4-flash-rs:multirow-scorer-20261206,DS4_STEP_TIMING=1"
K="CHECK=--off,CHECK=--arena2"
rm -f $O/RUN-DONE
echo "$(date -Is) run start xid=$(journalctl -k -b | grep -ci xid) arms=${ARMS:-all}" >> $O/runner.log
if [ -n "${ARMS:-}" ]; then
  env -u SHELLOPTS bash $O/session.sh $ARMS
else
  env -u SHELLOPTS bash $O/session.sh \
    "A1:abx,$CA,$K" "X64:abx,$CA,DS4_VERIFY_MX_TILES_UPTO=64,$K" "X48:abx,$CA,DS4_VERIFY_MX_TILES_UPTO=48,$K" "A2:abx,$CA,$K" \
    "B1:abx,$CB,$K" "X3:abx,$CB,DS4_DECODE_INDEX_MMA=3,$K" "B2:abx,$CB,$K"
fi
echo "$(date -Is) run done; xid=$(journalctl -k -b | grep -ci xid) $(docker ps --format '{{.Names}} {{.Image}}' | grep dsv41)" >> $O/runner.log
touch $O/RUN-DONE
