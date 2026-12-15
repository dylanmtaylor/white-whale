#!/bin/bash
# Item 1, stage 2: peer-staging flags (WW_PEER_REDUCE, WW_WIDE_STAGE), cold-run repeatability under P, flag bisect of
# the mixed diagnostic.
. /tmp/ww-inv/benchmarks/results/agents/session-pack-1214-inv-20261215/testlib.sh
PEER=moe::tests::peer_staging_boundary_preserves_expert_outputs
DIAG=model::batch::tests::cuda_mixed_diag
MIX=model::batch::tests::cuda_mixed_requests_finish_around_an_invalid_kv_session
log "stage 2 start; Xid $(xid)"
for b in main 1017; do
    t "peer-T-$b-noreduce-nowide" $b T $PEER WW_PEER_REDUCE=0 WW_WIDE_STAGE=0
    t "peer-T-$b-noreduce" $b T $PEER WW_PEER_REDUCE=0
done
t "peerdiag-T-main-nowide" main-diag T $PEER WW_WIDE_STAGE=0
t "peerdiag-P-main-nowide" main-diag P $PEER WW_WIDE_STAGE=0
t "peerdiag-P-main-noreduce-nowide" main-diag P $PEER WW_WIDE_STAGE=0 WW_PEER_REDUCE=0
for i in 2 3; do t "diag-P-main-diag-r$i" main-diag P $DIAG; done
t "diag-T-main-diag-r2" main-diag T $DIAG
t "mix-P-main-r2" main P $MIX
cd /tmp/ww-inv/benchmarks/results/agents/session-pack-1214-inv-20261215 || exit 2
python3 -I bisect.py batch > T/bisect-batch.txt 2>&1; log "bisect batch rc=$?: $(grep -E 'MINIMAL|full set' T/bisect-batch.txt | tr '\n' ' ' | cut -c1-400)"
python3 -I bisect.py cold > T/bisect-cold.txt 2>&1; log "bisect cold rc=$?: $(grep -E 'MINIMAL|full set' T/bisect-cold.txt | tr '\n' ' ' | cut -c1-400)"
log "stage 2 done; Xid $(xid)"
