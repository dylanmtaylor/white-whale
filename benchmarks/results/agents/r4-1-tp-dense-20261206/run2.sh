#!/bin/bash
# run2.sh: R4-1 attribution session (after run.sh's A1 / X / XT / A2). X and XT changed two things at once: TP dense off
# AND --chunk-size 512 (the binary requires it). P = TP dense on at chunk 512 (separates the chunk/prompt-path effect);
# FD = DS4_DECODE_FULL_DENSE=1 at the production chunk (owner-side full copies used only by decode: TP-off decode
# arithmetic, TP-on prompt path, +owner copies of the TP weights); A3 = production control.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r4-1-tp-dense-20261206
W=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine; IMG=ds4-flash-rs:tp2-r68d-20261206
C="WT=$W,DS4_IMAGE=$IMG,DS4_STEP_TIMING=1"; K="CHECK=--off,CHECK=--arena2"
rm -f $O/RUN-DONE
echo "$(date -Is) run2 start xid=$(journalctl -k -b | grep -ci xid) arms=${ARMS:-all}" >> $O/runner.log
if [ -n "${ARMS:-}" ]; then
  env -u SHELLOPTS bash $O/session.sh $ARMS
else
  env -u SHELLOPTS bash $O/session.sh \
    "P:abx,$C,DS4_PREFILL_CHUNK=512,$K" \
    "FD:abx,$C,DS4_DECODE_FULL_DENSE=1,$K" \
    "A3:abx,$C,$K"
fi
echo "$(date -Is) run2 done; xid=$(journalctl -k -b | grep -ci xid) $(docker ps --format '{{.Names}} {{.Image}}' | grep dsv41)" >> $O/runner.log
touch $O/RUN-DONE
