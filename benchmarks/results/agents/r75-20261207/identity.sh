#!/bin/bash
# r75 identity tests (GPU 1, or GPUs 1+2 for the two-device tests); no server running. One test run at a time.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r75-20261207
cd /tmp/ds4-r75
export CARGO_TARGET_DIR=/tmp/ds4-r75-target CUDA_HOME=/usr/local/cuda DS4_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff CUDA_DEVICE_ORDER=PCI_BUS_ID
B="cargo test --release --locked --features recipe-prefill,flashinfer-prefill"
L=${L:-$O/identity.log}; : > $L
run() { # run <name> <env...> -- <test> <extra args>
    local name=$1; shift; local envs=(); while [ "$1" != -- ]; do envs+=("$1"); shift; done; shift
    local t=$1; shift
    echo "=== $name $(date -Is) env=${envs[*]} test=$t $*" >> $L
    env "${envs[@]}" $B $t -- --ignored --nocapture "$@" > $O/identity-$name.out 2>&1; local rc=$?
    grep -E '^test |test result|bit-identical|identical|launch|MISMATCH|mismatch|differ|panicked|FAILED' $O/identity-$name.out | tail -25 >> $L
    echo "rc=$rc" >> $L
}
G1="CUDA_VISIBLE_DEVICES=1"; G12="CUDA_VISIBLE_DEVICES=1,2"
run expand_prepare $G1 -- cuda_expand_prepare_v2_matches_v1
run stable_dot_ws $G1 DS4_TEST_DEVICE=0 -- cuda_stable_dot_ws_matches
run route_topk_v2 $G1 DS4_TEST_DEVICE=0 -- cuda_route_topk_v2_matches
run fast_attn_v2 $G1 DS4_TEST_DEVICE=0 -- cuda_fast_attn_v2_matches_v1 --test-threads=1
run grouped_v1 $G1 DS4_TEST_DEVICE=0 -- cuda_grouped_sparse_fast_matches_per_session --test-threads=1
run grouped_v2 $G1 DS4_TEST_DEVICE=0 DS4_FAST_ATTN_V2=1 -- cuda_grouped_sparse_fast_matches_per_session --test-threads=1
run tp_split_v1 $G12 DS4_TEST_DEVICE=0 DS4_TEST_PEER=1 -- cuda_tp_head_split_attention_matches_single_gpu --test-threads=1
run tp_split_v2 $G12 DS4_TEST_DEVICE=0 DS4_TEST_PEER=1 DS4_FAST_ATTN_V2=1 -- cuda_tp_head_split_attention_matches_single_gpu --test-threads=1
for s in 0 1; do
  run index_select_s$s $G1 DS4_TEST_DEVICE=0 DS4_PREFILL_SAMPLED_TOPK=$s DS4_BATCH_TOPK=1 -- cuda_index_select_ --test-threads=1
done
run expert_grid_fb1 $G1 DS4_TEST_DEVICE=0 DS4_FAST_BUILD=1 -- cuda_expert_grid_fit_matches
run expert_grid_fbunset $G1 DS4_TEST_DEVICE=0 -- cuda_expert_grid_fit_matches
run qkv_prep $G1 DS4_TEST_DEVICE=0 -- cuda_qkv_prep_fuse_matches
run split_argmax $G12 DS4_TEST_DEVICE=1 DS4_TEST_PEER=0 -- cuda_split_argmax_matches_full
echo "IDENTITY-DONE $(date -Is)" >> $L
