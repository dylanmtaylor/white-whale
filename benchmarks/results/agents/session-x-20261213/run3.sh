#!/bin/bash
# Session X driver, block 3 copy of run.sh (hold_burst3.sh: + CLOSED; ESSAYS selectable) (adapted from session W's run.sh). Boot H (held, PRIME=cold): harness arms C R P C (phases c1,
# plan1) = G-0 + the runtime switch of the two new flags, then hold_h.sh (planning greedy digest). Burst boots
# (PRIME=none, held, emptied tier), hold_burst.sh each with PROBE=1 ESSAYS=1 OWN=1:
#   C* rr + oldest | R* rr + chain | P* rr + chain + protect | Y* arrival:short=32768 + chain (+ protect: YPROTECT=1)
# All burst boots: WW_PREFIX_PENDING_PIN=0 (= the rr default; required for the order flip under FCFS) and
# WW_TIMING_RESTORES=1 (observability, no fence). NO_RESTORE=1 on every harness run; the EXIT trap restores
# production (tools/ww up). STAGES selects stages (default "H C1 R1 C2 R2").
cd /home/theo/llm/white-whale || exit 2
S=$PWD/benchmarks/results/agents/session-x-20261213
IMG=${IMG:-white-whale:c7d35c8}
log() { echo "$(date -Is) $*" >> "$S/run.log"; }
xid() { journalctl -k -b 2>/dev/null | grep -ci xid; }
final() {
    if ! docker ps --format '{{.Names}}' | grep -qx white-whale; then
        docker ps -q -f name='^white-whale-bench$' | grep -q . && { log "bench container still up at exit: stop"; docker stop -t 120 white-whale-bench >> "$S/run.log" 2>&1; docker rm white-whale-bench >> "$S/run.log" 2>&1; }
        log "production not up at exit: tools/ww up"; python3 tools/ww up >> "$S/run.log" 2>&1
    fi
    log "end: Xid $(xid); /home free $(df -h --output=avail /home | tail -1); production: $(docker ps --format '{{.Names}} {{.Image}} {{.Status}}' | grep '^white-whale ')"
}
trap final EXIT
log "start stages [${STAGES:-H C1 R1 C2 R2}]; Xid $(xid); /home free $(df -h --output=avail /home | tail -1); image $IMG"
if docker ps --format '{{.Names}}' | grep -qx white-whale; then
    for _ in $(seq 1 60); do python3 -I "$S/idle_check.py" >> "$S/idle.log" 2>&1 && break; sleep 30; done
    python3 -I "$S/idle_check.py" > /dev/null 2>&1 || { log "production busy for 30 min"; exit 3; }
fi
lock() { for _ in $(seq 1 360); do flock -n /tmp/ds4-gpu-job.lock true && return 0; sleep 5; done; log "GPU lock busy 30 min"; exit 3; }
boot() {
    local name=$1 env=$2 prime=$3; shift 3
    lock
    log "boot $name prime=$prime BOOT_ENV=[$env] arms=[$*]; /home free $(df -h --output=avail /home | tail -1)"
    WW_IMAGE=$IMG STOP_PRODUCTION=1 HOLD=1 PRIME=$prime NO_RESTORE=1 RESTORE_IF_EXPIRED=1 HOLD_MAX_S=7200 \
        PHASES=c1,plan1 BOOT_ENV="$env" WW_BENCH_OUT=$S/$name WW_SESSION_DIR=$S \
        setsid nohup env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh "$@" > "$S/$name.out" 2>&1 < /dev/null &
    sleep 20
}
finish() {
    local name=$1 rc=$2
    for _ in $(seq 1 120); do [ -e "$S/$name/DONE" ] && break; sleep 10; done
    log "$name: hold rc=$rc, harness rc=$(cat "$S/$name/DONE" 2>/dev/null); Xid $(xid)"
    du -sh "$S/$name/prefix-scratch" >> "$S/run.log" 2>&1; rm -rf "$S/$name/prefix-scratch"
    log "$name: /home free $(df -h --output=avail /home | tail -1)"
    [ "$rc" = 0 ] || exit 4
    [ "$(xid)" = 519 ] || { log "Xid changed: stop"; exit 5; }
}
BASE_ENV="WW_PREFIX_PENDING_PIN=0 WW_TIMING_RESTORES=1"
FCFS="WW_PROMPT_ORDER=arrival:short=32768"
burst() { local st=$1 env=$2; boot "$st" "$env" none
    PROBE=1 ESSAYS=${ESSAYS:-1} OWN=1 CLOSED=${CLOSED:-0} env -u SHELLOPTS bash "$S/hold_burst3.sh" "$S/$st" "$st" > "$S/$st.hold.out" 2>&1; finish "$st" $?; }
for st in ${STAGES:-H C1 R1 C2 R2}; do
    case $st in
        H)  boot H "WW_PREFIX_TURN_STEPS=1" cold \
                C R:WW_PREFIX_EVICT=chain P:WW_PREFIX_EVICT=chain,WW_PREFIX_PROTECT_LAST=1 C
            env -u SHELLOPTS bash "$S/hold_h.sh" "$S/H" > "$S/H.hold.out" 2>&1; finish H $? ;;
        C*) burst "$st" "$BASE_ENV WW_PREFIX_EVICT=oldest" ;;
        R*) burst "$st" "$BASE_ENV WW_PREFIX_EVICT=chain" ;;
        P*) burst "$st" "$BASE_ENV WW_PREFIX_EVICT=chain WW_PREFIX_PROTECT_LAST=1" ;;
        Y*) burst "$st" "$FCFS $BASE_ENV WW_PREFIX_EVICT=chain$([ "${YPROTECT:-0}" = 1 ] && echo ' WW_PREFIX_PROTECT_LAST=1')" ;;
    esac
done
log "stages done"
