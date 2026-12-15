#!/bin/bash
# Item 1, stage 5: which production flags, together with WW_FUSE_RESIDUAL=1, make the first forward after Model::open
# differ from the warm one (cold2 bisect on bin fixdiag).
. /tmp/ww-inv/benchmarks/results/agents/session-pack-1214-inv-20261215/testlib.sh
cd /tmp/ww-inv/benchmarks/results/agents/session-pack-1214-inv-20261215 || exit 2
DIAG_BIN=fixdiag python3 -I bisect.py cold2 > T/bisect-cold2.txt 2>&1; log "bisect cold2 rc=$?: $(grep -E 'MINIMAL|full set' T/bisect-cold2.txt | tr '\n' ' ' | cut -c1-600)"
