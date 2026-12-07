#!/bin/bash
# r71 GPU identity tests (no server; GPUs 1,2 only). Each test runs alone; output in id-<name>.log, summary in idtests.out.
# The collect test runs push, direct and the no-wait negative control in one pass (flag and event mode); the second
# collect run sets DS4_HOP_FUSION_COLLECT=direct as asked (the test does not read it). Stage 1+3 tests re-run on this branch.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r71-20261206
cd /tmp/ds4-hop-collect
B="cargo test --release --locked --features recipe-prefill,flashinfer-prefill"
export CARGO_TARGET_DIR=/tmp/ds4-hop-collect-target CUDA_HOME=/usr/local/cuda DS4_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff CUDA_DEVICE_ORDER=PCI_BUS_ID
run() { # run <name> <CUDA_VISIBLE_DEVICES> <test> [ENV=VAL...]
  local n=$1 v=$2 t=$3; shift 3
  echo "=== $n $(date -Is) $*" >> $O/idtests.out
  env CUDA_VISIBLE_DEVICES=$v "$@" $B $t -- --ignored --nocapture > $O/id-$n.log 2>&1; local rc=$?
  echo "=== $n rc=$rc $(date -Is)" >> $O/idtests.out
  grep -E '^test |test result|bit-identical|identical|Error|panicked|negative' $O/id-$n.log | grep -v '^warning' | tail -8 >> $O/idtests.out
}
rm -f $O/idtests.out $O/ID-DONE
run hf-collect 1,2 cuda_hop_fusion_collect_matches_copy
run hf-collect-direct 1,2 cuda_hop_fusion_collect_matches_copy DS4_HOP_FUSION_COLLECT=direct
run hf-staging 1,2 cuda_hop_fusion_staging_matches_copy
run hf-tp-direct 1,2 cuda_hop_fusion_tp_wire_matches_copy DS4_TEST_PACK=/mnt/models/dsv41-flash-exl3 DS4_HOP_FUSION_TP_RETURN=direct
touch $O/ID-DONE
