#!/bin/bash
# Session M step 3: O1/O2 GPU tests (review order), racecheck, Part B microbench. Production must be stopped.
set -u
S=/home/theo/llm/white-whale/benchmarks/results/agents/session-m-20261212
cd /home/theo/llm/white-whale
exec 9>>/tmp/ds4-gpu-job.lock
flock -w 120 9 || { echo "lock busy" > $S/step3.status; exit 9; }
xid() { journalctl -k -b 2>/dev/null | grep -ci xid || true; }
export WW_FLASHINFER_DIR=$HOME/.cache/flashinfer-946200de-handoff
st() { echo "$(date -Is) $*" >> $S/step3.status; }
st "start xid=$(xid)"
for t in cuda_expert_grid_fit_matches cuda_fetch_split_matches_single_pass cuda_expert_epilogue_fuse_matches cuda_expert_flat_matches cuda_fetch_early_late_one_match; do
    timeout 900 env -u SHELLOPTS bash tools/test_gpu.sh "$t" -- --nocapture > $S/gpu-$t.log 2>&1
    st "$t rc=$? xid=$(xid)"
done
# racecheck once on the O2 test: the same env as tools/test_gpu.sh, the unit-test binary directly
BIN=$(grep -o 'target/release/build/white-whale/[0-9a-f]*/out/white_whale-[0-9a-f]*' $S/test-build.log | head -1)
uuids=$(nvidia-smi -i 1,2 --query-gpu=uuid --format=csv,noheader | paste -sd,)
( export CUDA_VISIBLE_DEVICES=$uuids WW_TEST_DEVICE=0 WW_TEST_PEER=1 WW_TEST_CUDA_DEVICE=0 WW_TEST_PACK=/mnt/models/dsv41-flash-exl3 \
    WW_DRAFTER=code WW_PREFIX_RAM_MIB=1024 WW_PREFIX_DISK_MIB=0 WW_PREFIX_DIR= WW_PROMPT_LOOKUP=1 \
    WW_OUTPUT_LOOKUP=repeated WW_ADAPTIVE_LOOKUP=1 WW_LOOKUP_K=128 WW_C1_OUTPUT_CONSENSUS=1 WW_AGENT_TEXT_CACHE=1 \
    WW_IDLE_TOOL_PREFILL_MAX_TOKENS=32768 WW_BATCH_TOPK=1 WW_EXTEND_REPETITION=1 WW_HEAD_ROW_TILES=1 WW_EXPERT_EVICTION=lfu
  timeout 1800 /usr/local/cuda/bin/compute-sanitizer --tool racecheck --racecheck-report all --print-limit 200 \
    "$BIN" cuda_fetch_early_late_one_match --include-ignored --test-threads=1 --nocapture ) > $S/racecheck.log 2>&1
st "racecheck rc=$? bin=$BIN xid=$(xid)"
for g in 1 2; do
    u=$(nvidia-smi -i $g --query-gpu=uuid --format=csv,noheader)
    CUDA_VISIBLE_DEVICES=$u timeout 600 $S/vrow-micro > $S/B-gpu$g.txt 2>&1
    st "micro gpu$g rc=$? xid=$(xid)"
done
st "done"
