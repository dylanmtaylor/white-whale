#!/bin/bash
# Step 4, second GPU test stage: (a) the three full-suite failures that name no missing flag, each alone (isolation);
# (b) the checkpoint end-to-end identity tests with production.env's WW_* settings (the documented way: tools/test_gpu.sh
# header), which the plain full-suite run cannot satisfy; (c) env_registry after the WW_REF_RECORD fix (CPU).
S=$(cd "$(dirname "$0")" && pwd); O=$S/T; mkdir -p "$O"
log() { echo "$(date -Is) $*" | tee -a "$O/runs.log" >> "$S/run.log"; }
cd /tmp/ww-1214 || exit 2
export WW_FLASHINFER_DIR=${WW_FLASHINFER_DIR:-$HOME/.cache/flashinfer-946200de-handoff}
docker ps --format '{{.Names}}' | grep -E -x 'white-whale|white-whale-bench' && { log "an engine is running: refuse"; exit 3; }
PROD=$(grep -E '^WW_' benchmarks/harness/production.env | grep -vE '^WW_(COLD_PLAN|SWAP_DIR|PREFIX_DIR)=' | xargs)
t() {  # t TAG [ENV...] -- FILTER
    local tag=$1; shift; local envs=(); while [ "$1" != -- ]; do envs+=("$1"); shift; done; shift
    local t0; t0=$(date +%s)
    env "${envs[@]}" env -u SHELLOPTS bash tools/test_gpu.sh "$1" -- --nocapture --exact > "$O/t2-$tag.log" 2>&1; local rc=$?
    log "T2 $tag ($1) rc=$rc in $(( $(date +%s) - t0 )) s: $(grep -E '^test result:' "$O/t2-$tag.log" | grep -v ' 0 passed; 0 failed' | tail -1)"
    git checkout -q -- src/api/testdata tests/fixtures/api ww-top/tests/fixtures 2>/dev/null
}
t mixed WW_X=1 -- model::batch::tests::cuda_mixed_requests_finish_around_an_invalid_kv_session
t deferred WW_X=1 -- model::tests::deferred_decoder_rebuilds_every_target_and_draft_checkpoint
t peerstage WW_X=1 -- moe::tests::peer_staging_boundary_preserves_expert_outputs
t envreg WW_X=1 -- env_registry::tests::unknown_names_are_reported
# shellcheck disable=SC2086
t mixedprod $PROD -- model::batch::tests::cuda_mixed_requests_finish_around_an_invalid_kv_session
# shellcheck disable=SC2086
t fuse $PROD -- model::tests::cuda_decode_fuse_identity
# shellcheck disable=SC2086
t pdl $PROD -- model::tests::cuda_pdl_decode_identity
# shellcheck disable=SC2086
t verifysplit $PROD -- model::tests::cuda_spec_sampling_verify_split_matches
# shellcheck disable=SC2086
t latehop $PROD WW_HOP_FUSION_TIMEOUT_MS=200 -- model::tests::cuda_hop_late_timeout_fails_its_own_step
log "T2 done; Xid $(journalctl -k -b 2>/dev/null | grep -ci xid)"
