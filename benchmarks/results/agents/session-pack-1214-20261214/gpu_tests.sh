#!/bin/bash
# Step 4: tools/test_gpu.sh (the #[ignore]d GPU and checkpoint tests, WW_DRAFTER=released, WW_TEST_PACK = the 1214
# pack) with production down. Inherits the session's GPU job lock (WW_GPU_LOCK_FD).
S=$(cd "$(dirname "$0")" && pwd); O=$S/T; mkdir -p "$O"
log() { echo "$(date -Is) $*" | tee -a "$O/runs.log" >> "$S/run.log"; }
cd /tmp/ww-1214 || exit 2
docker ps --format '{{.Names}}' | grep -E -x 'white-whale|white-whale-bench' && { log "an engine is running: refuse"; exit 3; }
log "GPU tests start; Xid $(journalctl -k -b 2>/dev/null | grep -ci xid)"
t0=$(date +%s)
WW_FLASHINFER_DIR=${WW_FLASHINFER_DIR:-$HOME/.cache/flashinfer-946200de-handoff} env -u SHELLOPTS bash tools/test_gpu.sh "$@" > "$O/test_gpu.log" 2>&1; rc=$?
log "test_gpu.sh rc=$rc in $(( $(date +%s) - t0 )) s; Xid $(journalctl -k -b 2>/dev/null | grep -ci xid)"
grep -E '^test result:|^running [0-9]+ tests|FAILED|panicked' "$O/test_gpu.log" | head -40 | tee -a "$O/runs.log" >> "$S/run.log"
exit $rc
