#!/bin/bash
# Session AD driver (from session AC's session.sh). Stages are popped one at a time from $S/queue (first line), so
# stages can be appended while it runs. Builds are not run here (done before, through tools/ww_build.sh).
#   A     boot_a.sh: production-compose boot of white-whale:4c1fe9e on a scratch tier, graceful down, G-1 (leaves production down)
#   T     gpu_tests.sh: native-fix tests + racecheck, late hop timeout, decode-fuse identity, resident-dispatch tests
#   C     boot C: white-whale:a6c6072 (production image), PRIME=cold, BOOT_ENV turn steps 1, harness arm C (c1,plan1), hold_t1.sh
#   X     boot X: white-whale:4c1fe9e, the same, then hold_t1.sh, hold_x.sh (G-0 greedy, API checks, SIGKILL restore)
#   R     boot R: 4c1fe9e PRIME=none, held, hold_r.sh (restore fixture, cold burst, forced refusals)
#   RS    boot RS: 4c1fe9e resident-dispatch stress (evictions forced), hold_rs.sh
#   RB    boot RB: 4c1fe9e resident-dispatch bracket, hold_rb.sh
#   UP    restore production now;  END  exit (the EXIT trap restores production)
cd /home/theo/llm/white-whale || exit 2
S=$PWD/benchmarks/results/agents/session-ad-20261213
X0=519
log() { echo "$(date -Is) $*" >> "$S/run.log"; }
xid() { journalctl -k -b 2>/dev/null | grep -ci xid || true; }
prod_up() { docker ps --format '{{.Names}}' | grep -qx white-whale; }
restore() {
    if ! prod_up || [ "$(docker inspect -f '{{.Config.Image}}' white-whale 2>/dev/null)" != white-whale:latest ]; then
        docker ps -q -f name='^white-whale-bench$' | grep -q . && { log "bench container still up: stop"; docker stop -t 120 white-whale-bench >> "$S/run.log" 2>&1; docker rm white-whale-bench >> "$S/run.log" 2>&1; }
        log "production not up (or not on white-whale:latest): tools/ww up"; env -u WW_TP2_IMAGE -u WW_HOST_PREFIX_DIR python3 tools/ww up >> "$S/run.log" 2>&1
    fi
}
final() {
    restore
    log "end: Xid $(xid); /home free $(df -h --output=avail /home | tail -1); production: $(docker ps --format '{{.Names}} {{.Image}} {{.Status}}' | grep '^white-whale ')"
}
trap final EXIT
log "session start (pid $$); Xid $(xid); /home free $(df -h --output=avail /home | tail -1)"
[ "$(xid)" = $X0 ] || { log "Xid not $X0 at start"; exit 5; }
xid_ok() { [ "$(xid)" = $X0 ] || { log "Xid changed ($X0 -> $(xid)) $1: stop"; : > "$S/queue"; touch "$S/ATTENTION"; exit 5; }; }
wait_idle() {
    prod_up || return 0
    for _ in $(seq 1 60); do python3 -I "$S/idle_check.py" >> "$S/idle.log" 2>&1 && return 0; sleep 30; done
    log "production busy for 30 min"; exit 3
}
lock() { for _ in $(seq 1 360); do flock -n /tmp/ds4-gpu-job.lock true && return 0; sleep 5; done; log "GPU lock busy 30 min"; exit 3; }
hold_queue() { [ -s "$S/queue" ] && cat "$S/queue" >> "$S/queue.held"; : > "$S/queue"; touch "$S/ATTENTION"; log "ATTENTION: $1 (rest of the queue moved to queue.held)"; }
boot() {  # boot NAME IMAGE BOOT_ENV PRIME PHASES ARMS...
    local name=$1 img=$2 env=$3 prime=$4 phases=$5; shift 5
    wait_idle; lock
    log "boot $name image=$img prime=$prime phases=$phases BOOT_ENV=[$env] arms=[$*]; /home free $(df -h --output=avail /home | tail -1)"
    WW_IMAGE=$img STOP_PRODUCTION=1 HOLD=1 PRIME=$prime NO_RESTORE=1 RESTORE_IF_EXPIRED=1 HOLD_MAX_S=12000 \
        PHASES=$phases BOOT_ENV="$env" WW_BENCH_OUT=$S/$name WW_SESSION_DIR=$S \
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
    xid_ok "after $name"
    [ "$rc" = 0 ] || hold_queue "$name hold rc=$rc"
}
IDLE_MAX=${IDLE_MAX:-3600}
idle=0
while :; do
    st=$(head -1 "$S/queue" 2>/dev/null)
    if [ -z "$st" ]; then
        [ $idle = 0 ] && log "queue empty: waiting (up to ${IDLE_MAX}s)"
        sleep 15; idle=$((idle + 15))
        [ $idle = 120 ] && restore
        [ $idle -ge "$IDLE_MAX" ] && { log "idle timeout"; break; }
        continue
    fi
    idle=0
    sed -i 1d "$S/queue"
    log "stage $st"
    [ "$(xid)" = $X0 ] || { log "Xid not $X0 before $st: stop"; break; }
    case $st in
        A) wait_idle; lock; env -u SHELLOPTS bash "$S/boot_a.sh" > "$S/A.out" 2>&1; log "A rc=$?"; xid_ok "after A" ;;
        T2) env -u SHELLOPTS bash "$S/gpu_tests2.sh" > "$S/T2.out" 2>&1; log "T2 rc=$?"; xid_ok "after T2" ;;
        T) env -u SHELLOPTS bash "$S/gpu_tests.sh" > "$S/T.out" 2>&1; log "T rc=$?"; xid_ok "after T" ;;
        C) boot C white-whale:a6c6072 "WW_PREFIX_TURN_STEPS=1" cold c1,plan1 C
           env -u SHELLOPTS bash "$S/hold_t1.sh" "$S/C" C > "$S/C.hold.out" 2>&1; finish C $? ;;
        X) boot X white-whale:4c1fe9e "WW_PREFIX_TURN_STEPS=1" cold c1,plan1 C
           env -u SHELLOPTS bash "$S/hold_x.sh" "$S/X" > "$S/X.hold.out" 2>&1; finish X $? ;;
        R) boot R white-whale:4c1fe9e "WW_TIMING_RESTORES=1" none ""
           env -u SHELLOPTS bash "$S/hold_r.sh" "$S/R" R > "$S/R.hold.out" 2>&1; finish R $? ;;
        RS) boot RS white-whale:4c1fe9e "$(cat "$S/RS.env" 2>/dev/null)" none ""
           env -u SHELLOPTS bash "$S/hold_rs.sh" "$S/RS" > "$S/RS.hold.out" 2>&1; finish RS $? ;;
        RB) boot RB white-whale:4c1fe9e "WW_PREFIX_TURN_STEPS=1" cold c6,c1,plan1 C A:WW_RESIDENT_DISPATCH=1 C
           env -u SHELLOPTS bash "$S/hold_rb.sh" "$S/RB" > "$S/RB.hold.out" 2>&1; finish RB $? ;;
        SH:*) f=${st#SH:}; env -u SHELLOPTS bash "$S/$f" > "$S/${f%.sh}.out" 2>&1; log "$st rc=$?"; xid_ok "after $st" ;;
        UP) restore ;;
        END) break ;;
        *) log "unknown stage $st" ;;
    esac
done
log "session loop done"
