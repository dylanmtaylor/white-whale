#!/bin/bash
# Item 1, stage 7: bin fx = fixed tests + the engine fix (side-stream tail weights resident first). The new test
# (T + three flags x3, P x2), the three fixed tests (T; mixed also P x2; peer with the legacy flags), and the
# checkpoint identity tests with production.env (decode fuse, PDL) as regression checks.
. /tmp/ww-inv/benchmarks/results/agents/session-pack-1214-inv-20261215/testlib.sh
FF=model::tests::cuda_first_forward_matches_the_warm_forward
MIX=model::batch::tests::cuda_mixed_requests_finish_around_an_invalid_kv_session
DEF=model::tests::deferred_decoder_rebuilds_every_target_and_draft_checkpoint
PEER=moe::tests::peer_staging_boundary_preserves_expert_outputs
log "stage 7 start; Xid $(xid)"
for i in 1 2 3; do t "ff-fx-T3-$i" fx T $FF WW_FUSE_RESIDUAL=1 WW_HC_SIDE_STREAM=1 WW_H_BF16=1; done
for i in 1 2 3; do t "ff-fx-P-$i" fx P $FF; done
t "fx-mix-T-1" fx T $MIX; t "fx-mix-T-2" fx T $MIX
t "fx-mix-P-1" fx P $MIX; t "fx-mix-P-2" fx P $MIX
t "fx-peer-T" fx T $PEER
t "fx-peer-T-legacy" fx T $PEER WW_PEER_REDUCE=0 WW_WIDE_STAGE=0
t "fx-def-T" fx T $DEF
t "fx-fuse-P" fx P model::tests::cuda_decode_fuse_identity
t "fx-pdl-P" fx P model::tests::cuda_pdl_decode_identity
log "stage 7 done; Xid $(xid)"
