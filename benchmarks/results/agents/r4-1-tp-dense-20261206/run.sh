#!/bin/bash
# run.sh: R4-1 DS4_TP_DENSE=0 bracket on the production image (env-only): A1, X (DS4_TP_DENSE=0), XT (DS4_TP_DENSE=0
# DS4_VERIFY_MX_TILES_UPTO=48), A2. The binary refuses --chunk-size > 512 without TP dense (model.rs: max_chunk 16384 only
# when tp2 && tp_dense), so the X arms also pass DS4_PREFILL_CHUNK=512 (production 12288); decode is unaffected by the
# chunk, the prompt path (prime, cold C6 warm-up wave) is.
# Every arm: abx workload (cold 404k prime, C6 404k 2 rounds, C1 404k 2 rounds, 25k C6 2 waves), DS4_STEP_TIMING=1.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r4-1-tp-dense-20261206
W=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine; IMG=ds4-flash-rs:tp2-r68d-20261206
C="WT=$W,DS4_IMAGE=$IMG,DS4_STEP_TIMING=1"; K="CHECK=--off,CHECK=--arena2"
rm -f $O/RUN-DONE
echo "$(date -Is) run start xid=$(journalctl -k -b | grep -ci xid) arms=${ARMS:-all}" >> $O/runner.log
if [ -n "${ARMS:-}" ]; then
  env -u SHELLOPTS bash $O/session.sh $ARMS
else
  env -u SHELLOPTS bash $O/session.sh \
    "A1:abx,$C,$K" \
    "X:abx,$C,DS4_TP_DENSE=0,DS4_PREFILL_CHUNK=512,$K" \
    "XT:abx,$C,DS4_TP_DENSE=0,DS4_VERIFY_MX_TILES_UPTO=48,DS4_PREFILL_CHUNK=512,$K" \
    "A2:abx,$C,$K"
fi
echo "$(date -Is) run done; xid=$(journalctl -k -b | grep -ci xid) $(docker ps --format '{{.Names}} {{.Image}}' | grep dsv41)" >> $O/runner.log
touch $O/RUN-DONE
