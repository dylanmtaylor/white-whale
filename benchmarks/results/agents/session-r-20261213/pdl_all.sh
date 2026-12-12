#!/bin/bash
# Session R PDL chain (review order): waits for phase G's end, builds the PDL test binary (probe warm-up fix) while
# production serves, then with production down: probe (four arms), plan step 2 (A/B/A images, flag off), identity +
# racecheck, and the held warm bracket (C P C P + pdl_hold.sh). The bracket's trap restores production. A failure or
# a new Xid restores production and stops.
cd /home/theo/llm/white-whale || exit 2
S=$PWD/benchmarks/results/agents/session-r-20261213
log() { echo "$(date -Is) $*" >> "$S/pdl_all.log"; }
stop() { log "stop: $1"; python3 tools/ww up >> "$S/pdl_all.log" 2>&1; exit 1; }
xid() { journalctl -k -b 2>/dev/null | grep -ci xid; }
for _ in $(seq 1 90); do grep -q "^end rc" "$S/phaseG.out" 2>/dev/null && break; sleep 60; done
grep -q "^end rc" "$S/phaseG.out" || { log "phase G not done"; exit 1; }
log "phase G: $(grep '^end rc' "$S/phaseG.out")"
docker ps --format '{{.Names}}' | grep -qx white-whale-bench && { log "bench container exists: no build"; exit 1; }
pgrep -x cargo > /dev/null && { log "cargo running"; exit 1; }
log "build test binary"
(cd /tmp/ww-pdl && WW_FLASHINFER_DIR=$HOME/.cache/flashinfer-946200de-handoff nice -n 10 cargo test --release --locked \
    --features recipe-prefill,flashinfer-prefill --no-run) > "$S/pdl-testbuild.log" 2>&1 || { log "test build failed"; exit 1; }
for _ in $(seq 1 60); do python3 -I "$S/idle_check.py" >> "$S/pdl_all.idle.log" 2>&1 && break; sleep 30; done
python3 -I "$S/idle_check.py" > /dev/null 2>&1 || { log "production busy for 30 min"; exit 3; }
x0=$(xid); log "production down (Xid $x0)"
python3 tools/ww down >> "$S/pdl_all.log" 2>&1
(cd /tmp/ww-pdl && WW_FLASHINFER_DIR=$HOME/.cache/flashinfer-946200de-handoff timeout 300 env -u SHELLOPTS bash tools/test_gpu.sh cuda_pdl_probe -- --nocapture) > "$S/pdl-probe2.log" 2>&1
log "probe rc=$? $(grep -c 'pdl probe' "$S/pdl-probe2.log") arms"
[ "$(xid)" = "$x0" ] || stop "Xid after probe"
LAST_NO_RESTORE=1 env -u SHELLOPTS bash "$S/pdl_step2.sh" || stop "step 2 failed"
log "step 2 done"
env -u SHELLOPTS bash "$S/pdl_identity.sh" >> "$S/pdl_all.log" 2>&1; rc=$?
log "identity script rc=$rc"
[ "$(xid)" = "$x0" ] || stop "Xid after identity"
[ $rc = 0 ] || stop "identity failed"
log "bracket boot"
WW_IMAGE=white-whale:pdl-e89de80 STOP_PRODUCTION=1 HOLD=1 PRIME=cold PHASES=c6,c1,25k,plan1,needle RESTORE=always \
    RESTORE_IF_EXPIRED=1 HOLD_MAX_S=16200 WW_BENCH_OUT=$S/PB \
    setsid nohup env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh C P:WW_PDL=1 C P:WW_PDL=1 > "$S/PB.out" 2>&1 < /dev/null &
sleep 20
env -u SHELLOPTS bash "$S/pdl_hold.sh" "$S/PB" > "$S/pdl_hold.out" 2>&1
log "pdl_hold rc=$?"
for _ in $(seq 1 120); do [ -e "$S/PB/DONE" ] && break; sleep 10; done
rm -rf "$S/PB/prefix-scratch"
log "bracket done rc=$(cat "$S/PB/DONE" 2>/dev/null); Xid $(xid); production: $(docker ps --format '{{.Names}} {{.Image}}' | grep '^white-whale ')"
