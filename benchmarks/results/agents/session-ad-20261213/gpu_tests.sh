#!/bin/bash
# Session AD steps 3 and 6 (gates 1-3): GPU tests with production down, run from a private copy of the unit-test
# binary (built from 4c1fe9e6, tools/ww_build.sh cargo test --no-run, own target/). Environment as tools/test_gpu.sh:
# its fixture flags; the checkpoint tests also take production.env's WW_* (without container paths), then
# test_gpu.sh's exports on top (prefix tier off). Each test's output: T/<name>.log; result line in run.log.
. "$(dirname "$0")/common.sh"
O=$S/T; D=$O; mkdir -p "$O"
cd "$ROOT" || exit 2
TB=/tmp/ww-ad/white_whale-tests
busy=$(nvidia-smi -i 1,2 --query-compute-apps=pid --format=csv,noheader)
[ -z "$busy" ] || { log "T: GPUs busy: $busy"; exit 3; }
UUIDS=$(nvidia-smi -i 1,2 --query-gpu=uuid --format=csv,noheader | paste -sd,)
FIX=(CUDA_VISIBLE_DEVICES=$UUIDS WW_TEST_DEVICE=0 WW_TEST_PEER=1 WW_TEST_CUDA_DEVICE=0 WW_TEST_PACK=/mnt/models/dsv41-flash-exl3
     WW_DRAFTER=code WW_PREFIX_RAM_MIB=1024 WW_PREFIX_DISK_MIB=0 WW_PREFIX_DIR= WW_PROMPT_LOOKUP=1
     WW_OUTPUT_LOOKUP=repeated WW_ADAPTIVE_LOOKUP=1 WW_LOOKUP_K=128 WW_C1_OUTPUT_CONSENSUS=1 WW_AGENT_TEXT_CACHE=1
     WW_IDLE_TOOL_PREFILL_MAX_TOKENS=32768 WW_BATCH_TOPK=1 WW_EXTEND_REPETITION=1 WW_HEAD_ROW_TILES=1 WW_EXPERT_EVICTION=lfu)
mapfile -t PROD < <(grep -E '^WW_' benchmarks/harness/production.env | grep -vE '^WW_(COLD_PLAN|SWAP_DIR|PREFIX_DIR)=')
# t NAME FILTER [ENV...]: plain fixture env;  tp NAME FILTER [ENV...]: production WW_* first, then the fixture env.
t() { local n=$1 f=$2; shift 2; one "$n" env -i HOME="$HOME" PATH="$PATH" "${FIX[@]}" "$@" "$TB" "$f" --include-ignored --exact --test-threads=1 --nocapture; }
tp() { local n=$1 f=$2; shift 2; one "$n" env -i HOME="$HOME" PATH="$PATH" "${PROD[@]}" "${FIX[@]}" "$@" "$TB" "$f" --include-ignored --exact --test-threads=1 --nocapture; }
one() {
    local n=$1; shift
    local x0; x0=$(xid); local t0; t0=$(date +%s)
    timeout 1800 "$@" > "$O/$n.log" 2>&1; local rc=$?
    log "TEST $n rc=$rc $(( $(date +%s) - t0 )) s: $(grep -E '^test result|^test .* (ok|FAILED)' "$O/$n.log" | tail -1) Xid $x0 -> $(xid)"
    [ "$(xid)" = "$X0" ] || { log "T: new Xid after $n: stop"; exit 5; }
    return $rc
}
log "T start; Xid $(xid)"
# 3. Native code review fixes
t hop_timeout hop::tests::cuda_hop_timeout_aborts_the_step
t spec_sampling runtime::tests::spec_sampling_kernels_match_the_cpu_reference
t spec_verify_split runtime::tests::spec_verify_split_kernel_matches_the_single_block
t slow_builder moe::tests::cuda_slow_builder_counts_every_missing_route
x0=$(xid)
env -i HOME="$HOME" PATH="$PATH" "${FIX[@]}" timeout 1800 compute-sanitizer --tool racecheck --racecheck-report hazard \
    --kernel-name "regex=build_decode_descriptors" "$TB" moe::tests::cuda_slow_builder_counts_every_missing_route \
    --include-ignored --exact --test-threads=1 > "$O/slow_builder_racecheck.log" 2>&1
log "TEST slow_builder_racecheck rc=$?: $(grep -E 'RACECHECK SUMMARY|hazard|^test result' "$O/slow_builder_racecheck.log" | tail -3 | tr '\n' '|') Xid $x0 -> $(xid)"
tp hop_late_timeout model::tests::cuda_hop_late_timeout_fails_its_own_step WW_HOP_FUSION_TIMEOUT_MS=200
tp decode_fuse_identity model::tests::cuda_decode_fuse_identity
# 6. Resident dispatch gates 1-3
t rd_kernels moe::dispatch::tests::cuda_resident_dispatch_kernels; rd=$?
if [ $rd = 0 ]; then
    one rd_padding python3 "$ROOT/tools/ww_measure.py" run ad-rd-padding -- env -i HOME="$HOME" PATH="$PATH" "${FIX[@]}" "$TB" \
        moe::dispatch::tests::cuda_resident_dispatch_padding_cost --include-ignored --exact --test-threads=1 --nocapture
    tp rd_identity model::tests::cuda_resident_dispatch_identity WW_COLD_PLAN=$ROOT/plans/cold-planning.json
else
    log "T: resident dispatch kernels failed (premise): padding and identity skipped"
fi
log "T done; Xid $(xid)"
touch "$O/ALL-DONE"
