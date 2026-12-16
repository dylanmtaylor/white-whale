#!/bin/bash
# Part 1 step 4: the GPU test cuda_pinned_draft_experts_match_pageable through tools/test_gpu.sh filtered to it, with the
# production environment (benchmarks/harness/production.env's WW_* values; the container paths WW_SWAP_DIR / WW_PREFIX_DIR
# and WW_COLD_PLAN dropped: no draft list, as the test requires). First try (test-1-oom.log) pointed WW_COLD_PLAN at the
# production plan: its 4,900 pinned cold experts (61 GiB) exceed tools/ww_build.sh's 32 GiB memory cap and the test
# process was killed (rc 137) before the first pass; the cold plan is not part of what the test compares. CUDA_* / RAYON names are not exported (production.env's CUDA_VISIBLE_DEVICES is container-local);
# test_gpu.sh maps WW_GPUS (default host cards 1, 2). Production and every harness engine must be down.
S=$(cd "$(dirname "$0")" && pwd); O=$S/T; mkdir -p "$O"
log() { echo "$(date -Is) $*" | tee -a "$O/runs.log" >> "$S/run.log"; }
cd /tmp/ww-cmp || exit 2
export WW_FLASHINFER_DIR=${WW_FLASHINFER_DIR:-$HOME/.cache/flashinfer-946200de-handoff}
docker ps --format '{{.Names}}' | grep -E -x 'white-whale|white-whale-bench|dsv41-flash-exl3' && { log "an engine is running: refuse"; exit 3; }
PROD=$(grep -E '^WW_' benchmarks/harness/production.env | grep -vE '^WW_(COLD_PLAN|SWAP_DIR|PREFIX_DIR)=' | xargs)
t0=$(date +%s)
# shellcheck disable=SC2086
env $PROD env -u SHELLOPTS bash tools/test_gpu.sh \
    moe::draft_pinned::tests::cuda_pinned_draft_experts_match_pageable -- --nocapture --exact > "$O/test.log" 2>&1; rc=$?
log "T draft pinned rc=$rc in $(( $(date +%s) - t0 )) s: $(grep -E '^test result:' "$O/test.log" | grep -v ' 0 passed; 0 failed' | tail -1) :: $(grep -E 'pageable|pinned|differ' "$O/test.log" | tail -4 | tr '\n' '|')"
git checkout -q -- src/api/testdata tests/fixtures/api ww-top/tests/fixtures 2>/dev/null
log "T done; Xid $(journalctl -k -b 2>/dev/null | grep -ci xid)"
exit $rc
