#!/bin/bash
# r73 GPU identity tests (no server; GPUs 1,2 only). Each test runs alone; output in id-<name>.log, summary in idtests.out.
# upload-stream: layers 0/2/20 x (1x1, 6x4 rows), off/on x4, built-in negative control (poisoned ring + skipped wait -> NaN).
# split-argmax: owner = container device 1 (host GPU 2), peer = 0 (host GPU 1); built-in negative control (wrong_tie merge).
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r73-20261207
cd /tmp/ds4-r73
B="cargo test --release --locked --features recipe-prefill,flashinfer-prefill"
export CARGO_TARGET_DIR=/tmp/ds4-r73-target CUDA_HOME=/usr/local/cuda DS4_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff CUDA_DEVICE_ORDER=PCI_BUS_ID
run() { # run <name> <test> [ENV=VAL...]
  local n=$1 t=$2; shift 2
  echo "=== $n $(date -Is) $*" >> $O/idtests.out
  env CUDA_VISIBLE_DEVICES=1,2 "$@" $B $t -- --ignored --nocapture > $O/id-$n.log 2>&1; local rc=$?
  echo "=== $n rc=$rc $(date -Is)" >> $O/idtests.out
  grep -E '^test |test result|bit-identical|identical|Error|panicked|negative|poison|NaN' $O/id-$n.log | grep -v '^warning' | tail -14 >> $O/idtests.out
}
rm -f $O/idtests.out $O/ID-DONE
run upload-stream cuda_upload_stream_matches_legacy DS4_TEST_PACK=/mnt/models/dsv41-flash-exl3 DS4_GROUP_ATTN=1 DS4_GROUP_ROT=1 DS4_GROUP_WIN=1 DS4_FAST_ATTN=1
#run split-argmax cuda_split_argmax_matches_full DS4_TEST_DEVICE=1 DS4_TEST_PEER=0
touch $O/ID-DONE
