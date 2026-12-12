#!/bin/bash
# Session R PDL racecheck (plan step 1, second half): compute-sanitizer racecheck on check-mode decode steps of the
# short prompt (WW_TEST_PDL_RACECHECK=1), converted kernels only, <= 45 min. The unit-test binary is under
# target/release/build/white-whale/<hash>/out/ with this cargo (not target/release/deps as tools/test_gpu.sh says).
# Production must be down.
S=/home/theo/llm/white-whale/benchmarks/results/agents/session-r-20261213
cd /tmp/ww-pdl || exit 2
xid() { journalctl -k -b 2>/dev/null | grep -ci xid; }
PENV=$(grep -E '^WW_' benchmarks/harness/production.env | grep -vE '^WW_(COLD_PLAN|SWAP_DIR|PREFIX_DIR)=' | xargs)
bin=$(ls -t target/release/build/white-whale/*/out/white_whale-* | grep -v '\.d$' | head -1)
uuids=$(nvidia-smi -i "${WW_GPUS:-1,2}" --query-gpu=uuid --format=csv,noheader | paste -sd,)
x0=$(xid); echo "$(date -Is) racecheck start: $bin (Xid $x0)"
# shellcheck disable=SC2086
timeout 2700 env $PENV CUDA_VISIBLE_DEVICES=$uuids WW_TEST_DEVICE=0 WW_TEST_PEER=1 WW_TEST_CUDA_DEVICE=0 \
    WW_TEST_PACK=/mnt/models/dsv41-flash-exl3 WW_TEST_PDL_RACECHECK=1 \
    WW_DRAFTER=code WW_PREFIX_RAM_MIB=1024 WW_PREFIX_DISK_MIB=0 WW_PREFIX_DIR= WW_PROMPT_LOOKUP=1 \
    WW_OUTPUT_LOOKUP=repeated WW_ADAPTIVE_LOOKUP=1 WW_LOOKUP_K=128 WW_C1_OUTPUT_CONSENSUS=1 WW_AGENT_TEXT_CACHE=1 \
    WW_IDLE_TOOL_PREFILL_MAX_TOKENS=32768 WW_BATCH_TOPK=1 WW_EXTEND_REPETITION=1 WW_HEAD_ROW_TILES=1 \
    WW_EXPERT_EVICTION=lfu \
    /usr/local/cuda/bin/compute-sanitizer --tool racecheck --racecheck-report hazard \
    --kernel-name "regex:mx_project|mx_sum|stable_dot|prepare|mix_update|hc_proj|normalize_rows_v2|qkv_prep|window_out_rot|hop_|route_topk|build_decode_descriptors" \
    "$bin" model::tests::cuda_pdl_decode_identity --include-ignored --exact --test-threads=1 --nocapture > "$S/pdl-racecheck.log" 2>&1
rc=$?; echo "$(date -Is) racecheck rc=$rc (Xid $(xid))"
