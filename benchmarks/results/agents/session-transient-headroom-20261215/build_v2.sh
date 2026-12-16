#!/bin/bash
# Between boots (no harness engine running, the session holds the GPU lock): v2 of WW_TRANSIENT_FLOOR_MIB.
# 1. failing-test-first: the v2 helpers stubbed to "do nothing", the new tests run and must fail;
# 2. the real helpers back, the full Rust suite (release, production features) must pass;
# 3. the image (LATEST=0) from the committed v2 HEAD.
S=$(cd "$(dirname "$0")" && pwd)
cd /tmp/ww-hr || exit 2
log() { echo "$(date -Is) $*" | tee -a "$S/run.log"; }
B="env -u SHELLOPTS bash tools/ww_build.sh"
F=src/moe/transient_floor.rs
cp "$F" /tmp/hr-work/tf2.keep
python3 - "$F" <<'PY'
import sys, pathlib
p = pathlib.Path(sys.argv[1]); s = p.read_text()
s = s.replace("    floor.saturating_sub(free)\n}", "    let _ = (free, floor); // STUB\n    0\n}", 1)
s = s.replace("    while bytes < needed {", "    let _ = (&mut evict_one, needed); // STUB\n    while false {", 1)
s = s.replace("        self.bytes = self.bytes.saturating_sub(free.saturating_sub(self.seen_free));", "        let _ = free; // STUB", 1)
assert s.count("STUB") == 3
p.write_text(s)
PY
log "v2 stub test run"
$B cargo test --release --locked --features recipe-prefill,flashinfer-prefill -- transient_floor > "$S/test-v2-stub.log" 2>&1; rc=$?
log "v2 stub tests rc=$rc (expected nonzero): $(grep -E '^test result' "$S/test-v2-stub.log" | head -1); failed: $(grep -cE '^test .* FAILED$' "$S/test-v2-stub.log")"
cp /tmp/hr-work/tf2.keep "$F"
git diff --quiet HEAD -- "$F" || { log "transient_floor.rs differs from HEAD after the stub run: stop"; exit 3; }
$B cargo test --release --locked --features recipe-prefill,flashinfer-prefill > "$S/test-v2-full.log" 2>&1; rc=$?
log "v2 full tests rc=$rc: $(grep -E '^test result' "$S/test-v2-full.log" | tr '\n' ' ' | cut -c1-300)"
[ $rc = 0 ] || exit 4
WW_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff LATEST=0 $B deploy/build-image.sh host > "$S/build_image_v2.log" 2>&1; rc=$?
log "v2 image rc=$rc: $(grep 'tagged white-whale' "$S/build_image_v2.log")"
exit $rc
