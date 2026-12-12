#!/bin/bash
# Session T L2: cuda_pdl_decode_identity on a pdl-check test build (arms 0 / 1 / check / 0, ~2k and ~34k prompts,
# discarded first pass), then the racecheck recipe (WW_TEST_PDL_RACECHECK=1, regex= filter, <= 45 min, killed when
# MemAvailable < 40 GiB). Production must be down (the caller stops it). Stops on a new Xid.
S=/home/theo/llm/white-whale/benchmarks/results/agents/session-t-20261213
cd /tmp/ww-pdl-lean || exit 2
export WW_FLASHINFER_DIR=$HOME/.cache/flashinfer-946200de-handoff
xid() { journalctl -k -b 2>/dev/null | grep -ci xid; }
PENV=$(grep -E '^WW_' benchmarks/harness/production.env | grep -vE '^WW_(COLD_PLAN|SWAP_DIR|PREFIX_DIR)=' | xargs)
x0=$(xid); echo "$(date -Is) identity start (Xid $x0)"
# shellcheck disable=SC2086
timeout 3000 env $PENV env -u SHELLOPTS bash tools/test_gpu.sh --pdl-check cuda_pdl_decode_identity -- --nocapture > "$S/l2-identity.log" 2>&1
rc=$?; echo "$(date -Is) identity rc=$rc (Xid $(xid))"
[ "$(xid)" = "$x0" ] || { echo "new Xid: stop"; exit 5; }
[ $rc = 0 ] || exit $rc
bin=$(ls -t target/release/build/white-whale/6729ec6ac966f5ab/out/white_whale-6729ec6ac966f5ab)
uuids=$(nvidia-smi -i "${WW_GPUS:-1,2}" --query-gpu=uuid --format=csv,noheader | paste -sd,)
echo "$(date -Is) racecheck start: $bin"
# shellcheck disable=SC2086
setsid env $PENV CUDA_VISIBLE_DEVICES=$uuids WW_TEST_DEVICE=0 WW_TEST_PEER=1 WW_TEST_CUDA_DEVICE=0 \
    WW_TEST_PACK=/mnt/models/dsv41-flash-exl3 WW_TEST_PDL_RACECHECK=1 \
    WW_DRAFTER=code WW_PREFIX_RAM_MIB=1024 WW_PREFIX_DISK_MIB=0 WW_PREFIX_DIR= WW_PROMPT_LOOKUP=1 \
    WW_OUTPUT_LOOKUP=repeated WW_ADAPTIVE_LOOKUP=1 WW_LOOKUP_K=128 WW_C1_OUTPUT_CONSENSUS=1 WW_AGENT_TEXT_CACHE=1 \
    WW_IDLE_TOOL_PREFILL_MAX_TOKENS=32768 WW_BATCH_TOPK=1 WW_EXTEND_REPETITION=1 WW_HEAD_ROW_TILES=1 \
    WW_EXPERT_EVICTION=lfu \
    timeout 2700 /usr/local/cuda/bin/compute-sanitizer --tool racecheck --racecheck-report hazard \
    --kernel-name "regex=mx_project|mx_sum|stable_dot|prepare|mix_update|hc_proj|normalize_rows_v2|qkv_prep|window_out_rot|hop_|route_topk|build_decode_descriptors" \
    "$bin" model::tests::cuda_pdl_decode_identity --include-ignored --exact --test-threads=1 --nocapture > "$S/l2-racecheck.log" 2>&1 &
pid=$!
while kill -0 $pid 2>/dev/null; do
    ma=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
    if [ "$ma" -lt 40 ]; then echo "$(date -Is) MemAvailable ${ma} GiB < 40: killing racecheck"; kill -TERM -- -$pid; sleep 10; kill -KILL -- -$pid 2>/dev/null; echo MEMKILL >> "$S/l2-racecheck.log"; fi
    sleep 15
done
wait $pid; rc=$?; echo "$(date -Is) racecheck rc=$rc (Xid $(xid))"
[ "$(xid)" = "$x0" ] || { echo "new Xid: stop"; exit 5; }
exit 0
