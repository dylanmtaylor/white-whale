#!/bin/bash
# partA.sh: F8 stage 1a GPU validation. Stops production, runs the model-free two-GPU exactness test twice (with and
# without the production selector flags) on host GPUs 1 and 2, then (only if both pass) session.sh: poison boot P8
# (DS4_CP_INDEX=1 DS4_DECODE_ARENA_POISON=1, id workload) and the A/B/A A1 / X8 / A2 on the cp-index image.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/f8-f2b-20261206
W=/tmp/ds4-cp-attn; IMG=ds4-flash-rs:cp-index-20261206
rm -f $O/PARTA-DONE
echo "$(date -Is) partA start xid=$(journalctl -k -b | grep -ci xid)" >> $O/runner.log
docker stop -t 240 dsv41-flash-rust >/dev/null 2>&1; docker rm dsv41-flash-rust >/dev/null 2>&1
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader >> $O/runner.log
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 1,2 --query-gpu=uuid --format=csv,noheader | paste -sd,)"
cd $W
ok=1
for v in prod plain; do
  if [ $v = prod ]; then e="DS4_PREFILL_SAMPLED_TOPK=1 DS4_BATCH_TOPK=1"; else e=""; fi
  env $e CUDA_HOME=/usr/local/cuda DS4_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff \
    cargo test --release --locked --features recipe-prefill,flashinfer-prefill cuda_cp_index -- --ignored --nocapture --test-threads=1 \
    > $O/gputest-cp-index-$v.log 2>&1
  rc=$?
  echo "$(date -Is) gputest $v rc=$rc $(grep '^test result' $O/gputest-cp-index-$v.log)" >> $O/runner.log
  [ $rc = 0 ] || ok=0
done
unset CUDA_VISIBLE_DEVICES
echo "$(date -Is) after gputests xid=$(journalctl -k -b | grep -ci xid)" >> $O/runner.log
if [ $ok = 1 ]; then
  env -u SHELLOPTS bash $O/session.sh \
    "P8:id,WT=$W,DS4_IMAGE=$IMG,DS4_CP_INDEX=1,DS4_DECODE_ARENA_POISON=1,CHECK=--cp,CHECK=--arena2" \
    "A1:abx,WT=$W,DS4_IMAGE=$IMG,DS4_STEP_TIMING=1,CHECK=--off,CHECK=--arena2" \
    "X8:abx,WT=$W,DS4_IMAGE=$IMG,DS4_CP_INDEX=1,DS4_STEP_TIMING=1,CHECK=--cp,CHECK=--arena2" \
    "A2:abx,WT=$W,DS4_IMAGE=$IMG,DS4_STEP_TIMING=1,CHECK=--off,CHECK=--arena2"
else
  echo "$(date -Is) gputest failed; restoring production" >> $O/runner.log
  source /home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/harness/lib.sh; restore_production
fi
echo "$(date -Is) partA done; $(docker ps --format '{{.Names}} {{.Image}}' | grep dsv41)" >> $O/runner.log
touch $O/PARTA-DONE
