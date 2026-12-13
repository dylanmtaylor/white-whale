#!/bin/bash
# Session AA driver (from session X's run.sh). Image white-whale:3e03ef8 (origin/main 3e03ef82). Stages (STAGES):
#   T    GPU identity tests of the normaliser levers (tools/test_gpu.sh; production stopped first, cargo lock held)
#   V    boot V (held, PRIME=cold, BOOT_ENV WW_PREFIX_TURN_STEPS=1): harness arms C B C (phases c1, plan1) = G-0,
#        then hold_v.sh: planning greedy digest, the normaliser bracket (BRACKET=0 skips it)
#   R* P* burst boots (PRIME=none, emptied private tier; plan burst-order-bracket.md 8.5): R = rr + chain,
#        P = R + WW_PREFIX_PROTECT_LAST=1; hold_burst.sh with ESSAYS=1 OWN=1 (no agents probe)
#   ST   stats boot (PRIME=none, WW_EXPERT_STATS): hold_st.sh (planning T = 1 at seed 20261210, then the greedy digest)
# NO_RESTORE=1 on every harness run; the EXIT trap restores production (tools/ww up).
cd /home/theo/llm/white-whale || exit 2
S=$PWD/benchmarks/results/agents/session-aa-20261213
IMG=${IMG:-white-whale:3e03ef8}
FI=/home/theo/.cache/flashinfer-946200de-handoff
log() { echo "$(date -Is) $*" >> "$S/run.log"; }
xid() { journalctl -k -b 2>/dev/null | grep -ci xid; }
final() {
    if ! docker ps --format '{{.Names}}' | grep -qx white-whale; then
        docker ps -q -f name='^white-whale-bench$' | grep -q . && { log "bench container still up at exit: stop"; docker stop -t 120 white-whale-bench >> "$S/run.log" 2>&1; docker rm white-whale-bench >> "$S/run.log" 2>&1; }
        [ "${KEEP_DOWN:-0}" = 1 ] && { log "KEEP_DOWN=1: production left down"; return; }
        log "production not up at exit: tools/ww up"; python3 tools/ww up >> "$S/run.log" 2>&1
    fi
    log "end: Xid $(xid); /home free $(df -h --output=avail /home | tail -1); production: $(docker ps --format '{{.Names}} {{.Image}} {{.Status}}' | grep '^white-whale ')"
}
trap final EXIT
log "start stages [$STAGES]; Xid $(xid); /home free $(df -h --output=avail /home | tail -1); image $IMG"
[ "$(xid)" = 519 ] || { log "Xid not 519 at start"; exit 5; }
if docker ps --format '{{.Names}}' | grep -qx white-whale; then
    for _ in $(seq 1 60); do python3 -I "$S/idle_check.py" >> "$S/idle.log" 2>&1 && break; sleep 30; done
    python3 -I "$S/idle_check.py" > /dev/null 2>&1 || { log "production busy for 30 min"; exit 3; }
fi
lock() { for _ in $(seq 1 360); do flock -n /tmp/ds4-gpu-job.lock true && return 0; sleep 5; done; log "GPU lock busy 30 min"; exit 3; }
boot() {
    local name=$1 env=$2 prime=$3; shift 3
    lock
    log "boot $name prime=$prime BOOT_ENV=[$env] arms=[$*]; /home free $(df -h --output=avail /home | tail -1)"
    WW_IMAGE=$IMG STOP_PRODUCTION=1 HOLD=1 PRIME=$prime NO_RESTORE=1 RESTORE_IF_EXPIRED=1 HOLD_MAX_S=9000 \
        PHASES=c1,plan1 BOOT_ENV="$env" WW_BENCH_OUT=$S/$name WW_SESSION_DIR=$S \
        setsid nohup env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh "$@" > "$S/$name.out" 2>&1 < /dev/null &
    sleep 20
}
finish() {
    local name=$1 rc=$2
    for _ in $(seq 1 120); do [ -e "$S/$name/DONE" ] && break; sleep 10; done
    log "$name: hold rc=$rc, harness rc=$(cat "$S/$name/DONE" 2>/dev/null); Xid $(xid)"
    du -sh "$S/$name/prefix-scratch" >> "$S/run.log" 2>&1
    docker run --rm -v "$S/$name:/d" alpine rm -rf /d/prefix-scratch >> "$S/run.log" 2>&1 || rm -rf "$S/$name/prefix-scratch"
    log "$name: /home free $(df -h --output=avail /home | tail -1)"
    [ "$rc" = 0 ] || exit 4
    [ "$(xid)" = 519 ] || { log "Xid changed: stop"; exit 5; }
}
gputests() {
    lock
    log "T: stopping production (tools/ww down)"
    touch "$S/production-stopped"
    python3 tools/ww down >> "$S/run.log" 2>&1
    sleep 5
    flock /tmp/ds4-gpu-job.lock flock /tmp/ww-cargo.lock env -u SHELLOPTS WW_FLASHINFER_DIR=$FI \
        timeout 1200 bash tools/test_gpu.sh spec_verify_split_kernel -- --nocapture > "$S/T-kernel.log" 2>&1
    log "T kernel rc=$? $(grep -E '^test result|mismatch' "$S/T-kernel.log" | tail -3 | tr '\n' ' ')"
    [ "$(xid)" = 519 ] || { log "Xid changed after T kernel: stop"; exit 5; }
    flock /tmp/ds4-gpu-job.lock flock /tmp/ww-cargo.lock env -u SHELLOPTS bash -c "
        set -a; . benchmarks/harness/production.env; set +a; unset WW_PREFIX_DIR WW_SWAP_DIR
        export WW_COLD_PLAN=$PWD/plans/cold-local.json WW_FLASHINFER_DIR=$FI
        timeout 2400 bash tools/test_gpu.sh cuda_spec_sampling_verify_split_matches -- --nocapture" > "$S/T-e2e.log" 2>&1
    log "T e2e rc=$? $(grep -E '^test result' "$S/T-e2e.log" | tail -2 | tr '\n' ' ')"
    [ "$(xid)" = 519 ] || { log "Xid changed after T e2e: stop"; exit 5; }
}
BASE_ENV="WW_PREFIX_PENDING_PIN=0 WW_TIMING_RESTORES=1"
burst() { local st=$1 env=$2; boot "$st" "$env" none
    PROBE=0 ESSAYS=1 OWN=1 env -u SHELLOPTS bash "$S/hold_burst.sh" "$S/$st" "$st" > "$S/$st.hold.out" 2>&1; finish "$st" $?; }
for st in $STAGES; do
    case $st in
        T)  gputests ;;
        V)  boot V "WW_PREFIX_TURN_STEPS=1" cold C B:WW_SPEC_VERIFY_HOIST_Q=1,WW_SPEC_VERIFY_PREFETCH=16 C
            BRACKET=${BRACKET:-1} env -u SHELLOPTS bash "$S/hold_v.sh" "$S/V" > "$S/V.hold.out" 2>&1; finish V $? ;;
        R*) burst "$st" "$BASE_ENV WW_PREFIX_EVICT=chain" ;;
        P*) burst "$st" "$BASE_ENV WW_PREFIX_EVICT=chain WW_PREFIX_PROTECT_LAST=1" ;;
        ST) boot ST "WW_EXPERT_STATS=/prefix/expert-stats.json" none
            env -u SHELLOPTS bash "$S/hold_st.sh" "$S/ST" > "$S/ST.hold.out" 2>&1; finish ST $? ;;
        *) log "unknown stage $st"; exit 2 ;;
    esac
done
log "stages done"
