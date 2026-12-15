#!/bin/bash
# Item 1, stage 4: the fixed peer-staging and deferred-decoder tests (bin fix = working tree), and diagnostic v2 (KV
# hashes: cold vs warm, predecessor, across processes; post-decode KV per batch size).
. /tmp/ww-inv/benchmarks/results/agents/session-pack-1214-inv-20261215/testlib.sh
PEER=moe::tests::peer_staging_boundary_preserves_expert_outputs
DEF=model::tests::deferred_decoder_rebuilds_every_target_and_draft_checkpoint
DIAG=model::batch::tests::cuda_mixed_diag
log "stage 4 start; Xid $(xid)"
t "fix-peer-T" fix T $PEER
t "fix-peer-T-legacy" fix T $PEER WW_PEER_REDUCE=0 WW_WIDE_STAGE=0
t "fix-peer-T-noreduce" fix T $PEER WW_PEER_REDUCE=0
t "fix-peer-T-nowide" fix T $PEER WW_WIDE_STAGE=0
t "v2-T-1" fixdiag T $DIAG
t "v2-T-2" fixdiag T $DIAG
for i in 1 2 3; do t "v2-P-$i" fixdiag P $DIAG; done
t "v2-P-nofuse" fixdiag P $DIAG WW_FUSE_RESIDUAL=0
t "fix-def-T" fix T $DEF
log "stage 4 done; Xid $(xid)"
