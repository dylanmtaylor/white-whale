#!/bin/bash
# r70 GPU identity tests (no server; GPUs 1,2 only). Each test runs alone; output in id-<name>.log, summary in idtests.out.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r70-20261206
cd /tmp/ds4-r70
B="cargo test --release --locked --features recipe-prefill,flashinfer-prefill"
export CARGO_TARGET_DIR=/tmp/ds4-r70-target CUDA_HOME=/usr/local/cuda DS4_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff CUDA_DEVICE_ORDER=PCI_BUS_ID
run() { # run <name> <CUDA_VISIBLE_DEVICES> <test> [ENV=VAL...]
  local n=$1 v=$2 t=$3; shift 3
  echo "=== $n $(date -Is) $*" >> $O/idtests.out
  env CUDA_VISIBLE_DEVICES=$v "$@" $B $t -- --ignored --nocapture > $O/id-$n.log 2>&1; local rc=$?
  echo "=== $n rc=$rc $(date -Is)" >> $O/idtests.out
  grep -E '^test |test result|bit-identical|identical|Error|panicked|negative' $O/id-$n.log | grep -v '^warning' | tail -8 >> $O/idtests.out
}
rm -f $O/idtests.out $O/ID-DONE
run hf-staging 1,2 cuda_hop_fusion_staging_matches_copy
run hf-tp-push 1,2 cuda_hop_fusion_tp_wire_matches_copy DS4_TEST_PACK=/mnt/models/dsv41-flash-exl3
run hf-tp-direct 1,2 cuda_hop_fusion_tp_wire_matches_copy DS4_TEST_PACK=/mnt/models/dsv41-flash-exl3 DS4_HOP_FUSION_TP_RETURN=direct
run hc-side 1 cuda_hc_side_stream_matches_legacy
run pbr-wide 1 wide_mxfp8_checks_groups_scales_and_workspace_reuse DS4_PREFILL_LT=1 DS4_TEST_DEVICE=0
touch $O/ID-DONE
