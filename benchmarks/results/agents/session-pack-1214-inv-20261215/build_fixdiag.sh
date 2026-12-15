#!/bin/bash
# Build stage (inside the session driver, no engine running): the fixed tests (working tree of /tmp/ww-inv) as
# bin/white_whale-fix, then the same tree plus diagnostic v2 (cuda_mixed_diag with KV hashes) as bin/white_whale-fixdiag.
S=/tmp/ww-inv/benchmarks/results/agents/session-pack-1214-inv-20261215
cd /tmp/ww-inv || exit 2
git diff -- src/ > "$S/fix.patch"
env -u SHELLOPTS bash "$S/build_tests.sh" /tmp/ww-inv fix || exit 1
cp src/batch.rs /tmp/ww-diag/batch.rs.keep
python3 -I /tmp/ww-diag/apply_diag2.py /tmp/ww-inv "$S/diag.patch" || exit 1
env -u SHELLOPTS bash "$S/build_tests.sh" /tmp/ww-inv fixdiag; rc=$?
cp /tmp/ww-diag/batch.rs.keep src/batch.rs
git diff --quiet -- src/batch.rs && echo "batch.rs restored"
exit $rc
