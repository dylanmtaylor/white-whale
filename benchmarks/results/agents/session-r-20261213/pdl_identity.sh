#!/bin/bash
# Session R PDL plan step 1 (after the probe and step 2): cuda_pdl_decode_identity (arms 0 / 1 / check / 0, ~2k and
# ~34k prompts) with the branch's production.env WW_* settings (container paths stripped), then the racecheck recipe
# (WW_TEST_PDL_RACECHECK=1, converted kernels only, <= 45 min). Production must be down (the caller stops it).
S=/home/theo/llm/white-whale/benchmarks/results/agents/session-r-20261213
cd /tmp/ww-pdl || exit 2
export WW_FLASHINFER_DIR=$HOME/.cache/flashinfer-946200de-handoff
xid() { journalctl -k -b 2>/dev/null | grep -ci xid; }
PENV=$(grep -E '^WW_' benchmarks/harness/production.env | grep -vE '^WW_(COLD_PLAN|SWAP_DIR|PREFIX_DIR)=' | xargs)
x0=$(xid); echo "$(date -Is) identity start (Xid $x0)"
# shellcheck disable=SC2086
timeout 3000 env $PENV env -u SHELLOPTS bash tools/test_gpu.sh cuda_pdl_decode_identity -- --nocapture > "$S/pdl-identity.log" 2>&1
rc=$?; echo "$(date -Is) identity rc=$rc (Xid $(xid))"
[ "$(xid)" = "$x0" ] || { echo "new Xid: stop"; exit 5; }
[ $rc = 0 ] || exit $rc
[ "${SKIP_RACE:-0}" = 1 ] && exit 0
bin=$(ls -t target/release/deps/white_whale-* | grep -v '\.d$' | head -1)
echo "$(date -Is) racecheck start: $bin"
# the variables test_gpu.sh exports
uuids=$(nvidia-smi -i "${WW_GPUS:-1,2}" --query-gpu=uuid --format=csv,noheader | paste -sd,)
# shellcheck disable=SC2086
timeout 2700 env $PENV CUDA_VISIBLE_DEVICES=$uuids WW_TEST_DEVICE=0 WW_TEST_PEER=1 WW_TEST_CUDA_DEVICE=0 \
    WW_TEST_PACK=/mnt/models/dsv41-flash-exl3 WW_TEST_PDL_RACECHECK=1 \
    WW_DRAFTER=code WW_PREFIX_RAM_MIB=1024 WW_PREFIX_DISK_MIB=0 WW_PREFIX_DIR= WW_PROMPT_LOOKUP=1 \
    WW_OUTPUT_LOOKUP=repeated WW_ADAPTIVE_LOOKUP=1 WW_LOOKUP_K=128 WW_C1_OUTPUT_CONSENSUS=1 WW_AGENT_TEXT_CACHE=1 \
    WW_IDLE_TOOL_PREFILL_MAX_TOKENS=32768 WW_BATCH_TOPK=1 WW_EXTEND_REPETITION=1 WW_HEAD_ROW_TILES=1 \
    WW_EXPERT_EVICTION=lfu \
    compute-sanitizer --tool racecheck --racecheck-report hazard \
    --kernel-name "regex:mx_project|mx_sum|stable_dot|prepare|mix_update|hc_proj|normalize_rows_v2|qkv_prep|window_out_rot|hop_|route_topk|build_decode_descriptors" \
    "$bin" cuda_pdl_decode_identity --include-ignored --exact --test-threads=1 --nocapture > "$S/pdl-racecheck.log" 2>&1
rc=$?; echo "$(date -Is) racecheck rc=$rc (Xid $(xid))"
