#!/bin/bash
# Item 1, stage 6: failing test first. bin tf = the fixed tests + cuda_first_forward_matches_the_warm_forward, no
# engine fix: the new test under T + the three flags (x3) and under P (x2); expected to fail.
. /tmp/ww-inv/benchmarks/results/agents/session-pack-1214-inv-20261215/testlib.sh
FF=model::tests::cuda_first_forward_matches_the_warm_forward
B=${1:-tf}
log "stage 6 ($B) start; Xid $(xid)"
for i in 1 2 3; do t "ff-$B-T3-$i" $B T $FF WW_FUSE_RESIDUAL=1 WW_HC_SIDE_STREAM=1 WW_H_BF16=1; done
for i in 1 2; do t "ff-$B-P-$i" $B P $FF; done
log "stage 6 ($B) done; Xid $(xid)"
