#!/bin/bash
# Session AC driver (from session AB's session.sh). Runs under ONE host build lock for the whole session:
#   flock /tmp/ww-cargo.lock env -u SHELLOPTS WW_FLASHINFER_DIR=... bash session.sh
# Nothing below takes /tmp/ww-cargo.lock again (a second flock on the file would deadlock against our own lock).
# Stages are popped one at a time from $S/queue (first line), so stages can be appended while it runs:
#   BUILD      image white-whale:a6c6072 (explicit tag; latest stays on production)
#   V          boot V: PRIME=cold, BOOT_ENV WW_PREFIX_TURN_STEPS=1, harness arms C S:WW_DRAFT_BATCH_SELECT=1 C
#              (phases c1, plan1) = G-0 + G1, then hold_v.sh (planning greedy digest, drafter-select T = 1 bracket,
#              coding guard reference, planning greedy with turn steps 0)
#   RC* / RP*  context-restore round 3, queue-pin-only arm: held cold boots PRIME=none, WW_TIMING_RESTORES=1
#              (+ WW_PREFIX_QUEUE_PIN=1 for RP*), hold_arm.sh (essays two-pass, P3a/P3b, C6 guard)
#   B          boot B: BOOT_ENV WW_COLD_PLAN=/plans/cold-planning.json WW_PREFIX_TURN_STEPS=1, PRIME=cold, harness arm C
#              (phases c1, plan1), then hold_b.sh (greedy identity, T = 1 per seed, coding guard)
#   TESTBUILD  cargo test --no-run (GPU test binaries; only for later stages that need them)
#   SH         run $S/stage.sh (pops $S/queue3: later stages, e.g. the roll)
#   UP         restore production now (tools/ww up)
#   END        exit (the EXIT trap restores production)
# An empty queue waits (production restored after 2 min idle) up to IDLE_MAX s, then exits.
cd /home/theo/llm/white-whale || exit 2
S=$PWD/benchmarks/results/agents/session-ac-20261213
IMG=${IMG:-white-whale:a6c6072}
X0=519
log() { echo "$(date -Is) $*" >> "$S/run.log"; }
xid() { journalctl -k -b 2>/dev/null | grep -ci xid || true; }
prod_up() { docker ps --format '{{.Names}}' | grep -qx white-whale; }
restore() {
    if ! prod_up; then
        docker ps -q -f name='^white-whale-bench$' | grep -q . && { log "bench container still up: stop"; docker stop -t 120 white-whale-bench >> "$S/run.log" 2>&1; docker rm white-whale-bench >> "$S/run.log" 2>&1; }
        log "production not up: tools/ww up"; python3 tools/ww up >> "$S/run.log" 2>&1
    fi
}
final() {
    restore
    log "end: Xid $(xid); /home free $(df -h --output=avail /home | tail -1); production: $(docker ps --format '{{.Names}} {{.Image}} {{.Status}}' | grep '^white-whale ')"
}
trap final EXIT
log "session start (pid $$); Xid $(xid); /home free $(df -h --output=avail /home | tail -1); image $IMG"
[ "$(xid)" = $X0 ] || { log "Xid not $X0 at start"; exit 5; }
xid_ok() { [ "$(xid)" = $X0 ] || { log "Xid changed ($X0 -> $(xid)) $1: stop"; : > "$S/queue"; touch "$S/ATTENTION"; exit 5; }; }
wait_idle() {
    prod_up || return 0
    for _ in $(seq 1 60); do python3 -I "$S/idle_check.py" >> "$S/idle.log" 2>&1 && return 0; sleep 30; done
    log "production busy for 30 min"; exit 3
}
lock() { for _ in $(seq 1 360); do flock -n /tmp/ds4-gpu-job.lock true && return 0; sleep 5; done; log "GPU lock busy 30 min"; exit 3; }
hold_queue() { [ -s "$S/queue" ] && cat "$S/queue" >> "$S/queue.held"; : > "$S/queue"; touch "$S/ATTENTION"; log "ATTENTION: $1 (rest of the queue moved to queue.held)"; }
boot() {
    local name=$1 env=$2 prime=$3 phases=$4; shift 4
    wait_idle; lock
    log "boot $name prime=$prime phases=$phases BOOT_ENV=[$env] arms=[$*]; /home free $(df -h --output=avail /home | tail -1)"
    WW_IMAGE=$IMG STOP_PRODUCTION=1 HOLD=1 PRIME=$prime NO_RESTORE=1 RESTORE_IF_EXPIRED=1 HOLD_MAX_S=12000 \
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
build() {
    log "BUILD: deploy/build-image.sh host $IMG (HEAD $(git rev-parse --short HEAD))"
    CARGO_BUILD_JOBS=8 nice -n 10 env -u SHELLOPTS bash deploy/build-image.sh host "$IMG" > "$S/build.log" 2>&1
    local rc=$?; log "BUILD image rc=$rc; $(docker image inspect --format '{{.Id}} {{index .Config.Labels "io.whitewhale.env-prefix"}}' "$IMG" 2>&1 | cut -c1-40)"
    [ $rc = 0 ] || hold_queue "image build failed"
}
testbuild() {
    CARGO_BUILD_JOBS=8 nice -n 10 cargo test --release --locked --features recipe-prefill,flashinfer-prefill --no-run > "$S/build-tests.log" 2>&1
    local rc=$?; log "TESTBUILD --no-run rc=$rc"
    [ $rc = 0 ] || hold_queue "test build failed"
}
rarm() {
    local st=$1 env="WW_TIMING_RESTORES=1"
    case $st in RP*) env="$env WW_PREFIX_QUEUE_PIN=1" ;; esac
    boot "$st" "$env" none c6,c1,25k
    env -u SHELLOPTS bash "$S/hold_arm.sh" "$S/$st" "$st" > "$S/$st.hold.out" 2>&1
    finish "$st" $?
}
IDLE_MAX=${IDLE_MAX:-1500}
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
        BUILD) build ;;
        TESTBUILD) testbuild ;;
        V) boot V "WW_PREFIX_TURN_STEPS=1" cold c1,plan1 C S:WW_DRAFT_BATCH_SELECT=1 C
           env -u SHELLOPTS bash "$S/hold_v.sh" "$S/V" > "$S/V.hold.out" 2>&1; finish V $? ;;
        RC*|RP*) rarm "$st" ;;
        B) boot B "WW_COLD_PLAN=/plans/cold-planning.json WW_PREFIX_TURN_STEPS=1" cold c1,plan1 C
           env -u SHELLOPTS bash "$S/hold_b.sh" "$S/B" > "$S/B.hold.out" 2>&1; finish B $? ;;
        SH) env -u SHELLOPTS bash "$S/stage.sh" >> "$S/stage.out" 2>&1; log "SH rc=$?"; xid_ok "after SH" ;;
        UP) restore ;;
        END) break ;;
        *) log "unknown stage $st" ;;
    esac
done
log "session loop done"
