#!/bin/bash
# Session AD step 3, the racecheck run that gpu_tests.sh missed (compute-sanitizer not on the driver's PATH).
. "$(dirname "$0")/common.sh"
O=$S/T; D=$O; cd "$ROOT" || exit 2
TB=/tmp/ww-ad/white_whale-tests
UUIDS=$(nvidia-smi -i 1,2 --query-gpu=uuid --format=csv,noheader | paste -sd,)
FIX=(CUDA_VISIBLE_DEVICES=$UUIDS WW_TEST_DEVICE=0 WW_TEST_PEER=1 WW_TEST_CUDA_DEVICE=0 WW_TEST_PACK=/mnt/models/dsv41-flash-exl3
     WW_DRAFTER=code WW_PREFIX_RAM_MIB=1024 WW_PREFIX_DISK_MIB=0 WW_PREFIX_DIR= WW_PROMPT_LOOKUP=1
     WW_OUTPUT_LOOKUP=repeated WW_ADAPTIVE_LOOKUP=1 WW_LOOKUP_K=128 WW_C1_OUTPUT_CONSENSUS=1 WW_AGENT_TEXT_CACHE=1
     WW_IDLE_TOOL_PREFILL_MAX_TOKENS=32768 WW_BATCH_TOPK=1 WW_EXTEND_REPETITION=1 WW_HEAD_ROW_TILES=1 WW_EXPERT_EVICTION=lfu)
x0=$(xid)
env -i HOME="$HOME" PATH="/usr/local/cuda/bin:$PATH" "${FIX[@]}" timeout 1800 /usr/local/cuda/bin/compute-sanitizer --tool racecheck --racecheck-report hazard \
    --kernel-name "regex=build_decode_descriptors" "$TB" moe::tests::cuda_slow_builder_counts_every_missing_route \
    --include-ignored --exact --test-threads=1 > "$O/slow_builder_racecheck.log" 2>&1
log "TEST slow_builder_racecheck rc=$?: $(grep -E 'RACECHECK SUMMARY|hazard|^test result' "$O/slow_builder_racecheck.log" | tail -3 | tr '\n' '|') Xid $x0 -> $(xid)"
# Resident dispatch identity, rerun: the first run stopped on its precondition (the second, restored control pass
# drafted more and took 199 decode steps, want >= 200), so more output tokens per arm.
mapfile -t PROD < <(grep -E '^WW_' benchmarks/harness/production.env | grep -vE '^WW_(COLD_PLAN|SWAP_DIR|PREFIX_DIR)=')
x0=$(xid); t0=$(date +%s)
env -i HOME="$HOME" PATH="$PATH" "${PROD[@]}" "${FIX[@]}" WW_COLD_PLAN=$ROOT/plans/cold-planning.json WW_TEST_PDL_TOKENS=2400 timeout 1800 "$TB" \
    model::tests::cuda_resident_dispatch_identity --include-ignored --exact --test-threads=1 --nocapture > "$O/rd_identity2.log" 2>&1
log "TEST rd_identity2 (WW_TEST_PDL_TOKENS=2400) rc=$? $(( $(date +%s) - t0 )) s: $(grep -E '^test result' "$O/rd_identity2.log" | tail -1) Xid $x0 -> $(xid)"
