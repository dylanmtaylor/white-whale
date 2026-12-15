#!/bin/bash
# Item 1, step 2 + 3: the three failing tests from both binaries (main = origin/main bacedfdb, 1017 = the 1017-pack
# tag), identical env; then the diagnostic binaries.
. /tmp/ww-inv/benchmarks/results/agents/session-pack-1214-inv-20261215/testlib.sh
MIX=model::batch::tests::cuda_mixed_requests_finish_around_an_invalid_kv_session
DEF=model::tests::deferred_decoder_rebuilds_every_target_and_draft_checkpoint
PEER=moe::tests::peer_staging_boundary_preserves_expert_outputs
DIAG=model::batch::tests::cuda_mixed_diag
log "GPU tests start; Xid $(xid)"
for b in main 1017; do
    t "mix-T-$b" $b T $MIX
    t "mix-P-$b" $b P $MIX
    t "peer-T-$b" $b T $PEER
done
for b in main-diag 1017-diag; do
    t "diag-T-$b" $b T $DIAG
    t "diag-P-$b" $b P $DIAG
    t "peerdiag-T-$b" $b T $PEER
done
for b in main 1017; do
    t "def-T-$b" $b T $DEF
done
log "GPU tests done; Xid $(xid)"
