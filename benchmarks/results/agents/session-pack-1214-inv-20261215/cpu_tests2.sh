#!/bin/bash
# CPU checks between boots, second pass (after the env-registry test fix): cargo test with the production features;
# the Python suite with the session driver's lock descriptor closed and its WW_* removed (the first pass inherited
# them, and two warm_bracket tests saw the held lock).
S=/tmp/ww-inv/benchmarks/results/agents/session-pack-1214-inv-20261215
cd /tmp/ww-inv || exit 2
log() { echo "$(date -Is) $*" | tee -a "$S/run.log"; }
export WW_RECIPE_DIR=/mnt/models/dsv41-flash-1214-exl3/recipe WW_PACK=/mnt/models/dsv41-flash-1214-exl3
export WW_FLASHINFER_DIR=${WW_FLASHINFER_DIR:-$HOME/.cache/flashinfer-946200de-handoff}
CUDA_VISIBLE_DEVICES= env -u SHELLOPTS bash tools/ww_build.sh cargo test --release --locked --features recipe-prefill,flashinfer-prefill > "$S/cpu-cargo2.log" 2>&1
log "cpu cargo test (2) rc=$?: $(grep -E '^test result:' "$S/cpu-cargo2.log" | tr '\n' ' ' | cut -c1-500)"
env -u WW_GPU_LOCK_FD -u WW_SESSION_DIR WW_TEST_SANDBOX=1 python3 -m unittest discover -s tests -p 'test_*.py' > "$S/cpu-py2.log" 2>&1 9>&-
log "python unittest (2) rc=$?: $(tail -1 "$S/cpu-py2.log")"
{ python3 tools/check_links.py && python3 tools/check_names.py && python3 tools/gen_configuration.py --check && python3 tools/gen_notes_index.py --check; } > "$S/cpu-docs2.log" 2>&1
log "docs checks (2) rc=$?: $(tail -2 "$S/cpu-docs2.log" | tr '\n' ' ')"
exit 0
