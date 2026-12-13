#!/bin/bash
# Session Y driver (from session X's run.sh): the context-restore bracket, round 2
# (benchmarks/harness/plans/context-restore-bracket.md). One held cold boot per arm (PRIME=none, emptied private tier),
# hold_arm.sh each. Arms (BOOT_ENV on top of production.env; all WW_TIMING_RESTORES=1, observability only):
#   C* control: WW_PREFIX_CHECKSUM=sha256 (today's restore path)   A* WW_PREFIX_RESTORE_ASYNC=1 (xxh3 files)
#   T* async + WW_AGENT_TEXT_CACHE_MIB=128                           X* xxh3 files, synchronous restores
#   suffix f (e.g. C2f, A2f): WW_TOKENIZER=fast flipped after the warm-up (the plan's tokeniser flip).
# NO_RESTORE=1 on every harness run; the EXIT trap restores production (tools/ww up). STAGES selects the stages.
ROOT=/home/theo/llm/white-whale/.claude/worktrees/agent-a2e173eeb5747cc53
cd "$ROOT" || exit 2
S=$ROOT/benchmarks/results/agents/session-y-20261213
IMG=${IMG:-white-whale:7e6a429}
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
log "start stages [${STAGES:-C1 A1 T1 C2f A2f T2}]; Xid $(xid); /home free $(df -h --output=avail /home | tail -1); image $IMG"
if docker ps --format '{{.Names}}' | grep -qx white-whale; then
    for _ in $(seq 1 60); do python3 -I "$S/idle_check.py" >> "$S/idle.log" 2>&1 && break; sleep 30; done
    python3 -I "$S/idle_check.py" > /dev/null 2>&1 || { log "production busy for 30 min"; exit 3; }
fi
lock() { for _ in $(seq 1 360); do flock -n /tmp/ds4-gpu-job.lock true && return 0; sleep 5; done; log "GPU lock busy 30 min"; exit 3; }
boot() {
    local name=$1 env=$2
    lock
    log "boot $name BOOT_ENV=[$env]; /home free $(df -h --output=avail /home | tail -1)"
    WW_IMAGE=$IMG STOP_PRODUCTION=1 HOLD=1 PRIME=none NO_RESTORE=1 RESTORE_IF_EXPIRED=1 HOLD_MAX_S=5400 \
        BOOT_ENV="$env" WW_BENCH_OUT=$S/$name WW_SESSION_DIR=$S \
        setsid nohup env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh > "$S/$name.out" 2>&1 < /dev/null &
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
BASE_ENV="WW_TIMING_RESTORES=1"
for st in ${STAGES:-C1 A1 T1 C2f A2f T2}; do
    case $st in
        C*) env="$BASE_ENV WW_PREFIX_CHECKSUM=sha256" ;;
        A*) env="$BASE_ENV WW_PREFIX_RESTORE_ASYNC=1" ;;
        T*) env="$BASE_ENV WW_PREFIX_RESTORE_ASYNC=1 WW_AGENT_TEXT_CACHE_MIB=128" ;;
        X*) env="$BASE_ENV" ;;
        *) log "unknown stage $st"; exit 2 ;;
    esac
    tokfast=0; case $st in *f) tokfast=1 ;; esac
    boot "$st" "$env"
    TOKFAST=$tokfast env -u SHELLOPTS bash "$S/hold_arm.sh" "$S/$st" "$st" > "$S/$st.hold.out" 2>&1; finish "$st" $?
done
log "stages done"
