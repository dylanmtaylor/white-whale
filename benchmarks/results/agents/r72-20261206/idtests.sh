#!/bin/bash
# r72 GPU identity tests (no server; GPUs 1,2 only). Each test runs alone; output in id-<name>.log, summary in idtests.out.
# Both direct tests run copy / direct / x-push(or push) / no-wait negative control in one pass, flag and event mode.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r72-20261206
cd /tmp/ds4-direct-staging
B="cargo test --release --locked --features recipe-prefill,flashinfer-prefill"
export CARGO_TARGET_DIR=/tmp/ds4-direct-staging-target CUDA_HOME=/usr/local/cuda DS4_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff CUDA_DEVICE_ORDER=PCI_BUS_ID
run() { # run <name> <CUDA_VISIBLE_DEVICES> <test> [ENV=VAL...]
  local n=$1 v=$2 t=$3; shift 3
  echo "=== $n $(date -Is) $*" >> $O/idtests.out
  env CUDA_VISIBLE_DEVICES=$v DS4_TEST_DEVICE=0 DS4_TEST_PEER=1 "$@" $B $t -- --ignored --nocapture > $O/id-$n.log 2>&1; local rc=$?
  echo "=== $n rc=$rc $(date -Is)" >> $O/idtests.out
  grep -E '^test |test result|bit-identical|identical|Error|panicked|negative|poison' $O/id-$n.log | grep -v '^warning' | tail -12 >> $O/idtests.out
}
rm -f $O/idtests.out $O/ID-DONE
run hf-staging-direct 1,2 cuda_hop_fusion_staging_direct_matches_copy
run hf-tp-input-direct 1,2 cuda_hop_fusion_tp_input_direct_matches_copy DS4_TEST_PACK=/mnt/models/dsv41-flash-exl3
run hf-staging 1,2 cuda_hop_fusion_staging_matches_copy
run hf-collect 1,2 cuda_hop_fusion_collect_matches_copy
touch $O/ID-DONE
