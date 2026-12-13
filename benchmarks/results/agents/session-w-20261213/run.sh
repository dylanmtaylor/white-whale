#!/bin/bash
# Session W driver. Boot H (held): harness arms C A E C (phases c1, plan1; PRIME=cold) = G-0 + plan section 1, then
# hold_h.sh (G-0 planning, B1). Then six cold burst boots (PRIME=none, held): C1 X1a X2a C2 X2b X1b, hold_burst.sh each.
# NO_RESTORE=1 on every harness run; this script's EXIT trap restores production (tools/ww up) and records it.
# STAGES (default "H C1 X1a X2a C2 X2b X1b") selects stages.
cd /home/theo/llm/white-whale || exit 2
S=$PWD/benchmarks/results/agents/session-w-20261213
IMG=${IMG:-white-whale:f82531f}
log() { echo "$(date -Is) $*" >> "$S/run.log"; }
xid() { journalctl -k -b 2>/dev/null | grep -ci xid; }
final() {
    if ! docker ps --format '{{.Names}}' | grep -qx white-whale; then
        docker ps -q -f name='^white-whale-bench$' | grep -q . && { log "bench container still up at exit: compose down"; docker stop -t 120 white-whale-bench >> "$S/run.log" 2>&1; docker rm white-whale-bench >> "$S/run.log" 2>&1; }
        log "production not up at exit: tools/ww up"; python3 tools/ww up >> "$S/run.log" 2>&1
    fi
    log "end: Xid $(xid); /home free $(df -h --output=avail /home | tail -1); production: $(docker ps --format '{{.Names}} {{.Image}} {{.Status}}' | grep '^white-whale ')"
}
trap final EXIT
log "start; Xid $(xid); /home free $(df -h --output=avail /home | tail -1); image $IMG"
if docker ps --format '{{.Names}}' | grep -qx white-whale; then
    for _ in $(seq 1 60); do python3 -I "$S/idle_check.py" >> "$S/idle.log" 2>&1 && break; sleep 30; done
    python3 -I "$S/idle_check.py" > /dev/null 2>&1 || { log "production busy for 30 min"; exit 3; }
fi
lock() { for _ in $(seq 1 360); do flock -n /tmp/ds4-gpu-job.lock true && return 0; sleep 5; done; log "GPU lock busy 30 min"; exit 3; }
# boot NAME BOOT_ENV PRIME [ARMS...]: start the harness in the background.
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
PIN="WW_PREFIX_PENDING_PIN=0"
FCFS="WW_PROMPT_ORDER=arrival:short=32768"
for st in ${STAGES:-H C1 X1a X2a C2 X2b X1b}; do
    case $st in
        H)  boot H "WW_PREFIX_TURN_STEPS=1 $PIN WW_PREFIX_EVICT=oldest" cold \
                C "A:$FCFS" E:WW_PREFIX_EVICT=burst,WW_PREFIX_SHARE_EXTENT=step C
            env -u SHELLOPTS bash "$S/hold_h.sh" "$S/H" > "$S/H.hold.out" 2>&1; finish H $? ;;
        C*) boot "$st" "$PIN WW_PREFIX_EVICT=oldest" none
            PROBE=1 NREF=$([ "$st" = C1 ] && echo 1 || echo 0) env -u SHELLOPTS bash "$S/hold_burst.sh" "$S/$st" "$st" > "$S/$st.hold.out" 2>&1; finish "$st" $? ;;
        X1*) boot "$st" "$FCFS $PIN WW_PREFIX_EVICT=oldest" none
            PROBE=0 env -u SHELLOPTS bash "$S/hold_burst.sh" "$S/$st" "$st" > "$S/$st.hold.out" 2>&1; finish "$st" $? ;;
        X2*) boot "$st" "$FCFS $PIN WW_PREFIX_EVICT=burst" none
            B2=$([ "$st" = X2a ] && echo 2026121301 || echo 2026121302) \
            B2_PRE=$([ "$st" = X2a ] && echo "Here is a Python script:" || echo "Here is my Python module:") \
            PROBE=1 env -u SHELLOPTS bash "$S/hold_burst.sh" "$S/$st" "$st" > "$S/$st.hold.out" 2>&1; finish "$st" $? ;;
    esac
done
log "all stages done"
