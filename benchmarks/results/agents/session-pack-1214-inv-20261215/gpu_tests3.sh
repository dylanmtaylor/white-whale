#!/bin/bash
# Item 1, stage 3: confirm the bisect results (two samples each) and locate the T-env batch dependence.
. /tmp/ww-inv/benchmarks/results/agents/session-pack-1214-inv-20261215/testlib.sh
DIAG=model::batch::tests::cuda_mixed_diag
log "stage 3 start; Xid $(xid)"
for i in 1 2; do
    t "c3-P-nofuse-$i" main-diag P $DIAG WW_FUSE_RESIDUAL=0
    t "c3-P-noside-$i" main-diag P $DIAG WW_HC_SIDE_STREAM=0
    t "c3-P-sync-$i" main-diag P $DIAG WW_DEBUG_SYNC=1
    t "c3-T-fuse-$i" main-diag T $DIAG WW_FUSE_RESIDUAL=1
    t "c3-T-fuse-side-$i" main-diag T $DIAG WW_FUSE_RESIDUAL=1 WW_HC_SIDE_STREAM=1
done
t "b3-T-norowtiles" main-diag T $DIAG WW_HEAD_ROW_TILES=0
t "b3-T-nobatchtopk" main-diag T $DIAG WW_BATCH_TOPK=0
t "b3-T-fastrms-2" main-diag T $DIAG WW_FAST_RMS=1
t "b3-P-rowtiles0" main-diag P $DIAG WW_HEAD_ROW_TILES=0
log "stage 3 done; Xid $(xid)"
