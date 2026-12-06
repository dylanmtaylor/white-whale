#!/bin/bash
# run3.sh: session 3 after GX3's hang (watchdog: C1 stalled after the C1 nsys capture stop, 08:11-08:16). Gates with the same
# light-nsys schedule: GX64 (R3-2 UPTO=64), GB (R3-4 image, flag off: does the C1 capture stop hang without mode 3?),
# GX3b (R3-4 mode 3 repeat).
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r3-kernels-20261206
CA="WT=/tmp/ds4-owner-kernels,DS4_IMAGE=ds4-flash-rs:verify-tiles-20261206,DS4_STEP_TIMING=1"
CB="WT=/tmp/ds4-multirow-scorer,DS4_IMAGE=ds4-flash-rs:multirow-scorer-20261206,DS4_STEP_TIMING=1"
K="CHECK=--off,CHECK=--arena2"
rm -f $O/RUN-DONE
echo "$(date -Is) run3 start xid=$(journalctl -k -b | grep -ci xid) arms=${ARMS:-all}" >> $O/runner.log
if [ -n "${ARMS:-}" ]; then
  env -u SHELLOPTS bash $O/session.sh $ARMS
else
  env -u SHELLOPTS bash $O/session.sh \
    "GX64:gate,$CA,DS4_VERIFY_MX_TILES_UPTO=64,$K" "GB:gate,$CB,$K" "GX3b:gate,$CB,DS4_DECODE_INDEX_MMA=3,$K"
fi
echo "$(date -Is) run3 done; xid=$(journalctl -k -b | grep -ci xid) $(docker ps --format '{{.Names}} {{.Image}}' | grep dsv41)" >> $O/runner.log
touch $O/RUN-DONE
