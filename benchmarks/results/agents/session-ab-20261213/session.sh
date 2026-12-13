#!/bin/bash
# Session AB driver (from session AA's run.sh). Runs under ONE host build lock for the whole session:
#   flock /tmp/ww-cargo.lock env -u SHELLOPTS WW_FLASHINFER_DIR=... bash session.sh
# so the image build, the test builds and every GPU run never overlap another CPU build. Nothing below takes
# /tmp/ww-cargo.lock again (a second flock on the file would deadlock against our own lock).
# Stages are read one at a time from $S/queue (first line popped), so stages can be appended while it runs:
#   BUILD    image white-whale:6d2b492 (explicit tag; latest stays on production) + cargo test --no-run
#   T        decode-fuse GPU gates (tools/test_gpu.sh, production stopped): kernels, TP wire (push / direct return),
#            collect, end-to-end identity. A failure moves the rest of the queue to queue.held and waits.
#   S        forward-progress stress boot (plan step 1b): WW_DECODE_FUSE=prep,hop,entry from boot, cold prime, harness
#            arms F1 F2 (phase c6), then hold_s.sh (~10 min C6 fused, C6 control, planning greedy with fusion off)
#   V        bracket boot (plan step 2): PRIME=cold, BOOT_ENV WW_PREFIX_TURN_STEPS=1, harness arms C A C (c1, plan1)
#            = G-0 + G1, then hold_v.sh (planning greedy digest, T = 1 bracket, code-edit arms, optional confirmation)
#   UP       restore production now (tools/ww up)
#   END      exit (the EXIT trap restores production)
# An empty queue waits (production restored after 2 min idle) up to IDLE_MAX s, then exits.
# NO_RESTORE=1 on every harness run; the EXIT trap restores production.
cd /home/theo/llm/white-whale || exit 2
S=$PWD/benchmarks/results/agents/session-ab-20261213
IMG=${IMG:-white-whale:6d2b492}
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
xid_ok() { [ "$(xid)" = $X0 ] || { log "Xid changed ($X0 -> $(xid)) $1: stop"; exit 5; }; }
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
    log "BUILD: deploy/build-image.sh host $IMG"
    CARGO_BUILD_JOBS=8 nice -n 10 env -u SHELLOPTS bash deploy/build-image.sh host "$IMG" > "$S/build.log" 2>&1
    local rc=$?; log "BUILD image rc=$rc; $(docker image inspect --format '{{.Id}} {{index .Config.Labels "io.whitewhale.env-prefix"}}' "$IMG" 2>&1 | cut -c1-40)"
    [ $rc = 0 ] || { hold_queue "image build failed"; return; }
    CARGO_BUILD_JOBS=8 nice -n 10 cargo test --release --locked --features recipe-prefill,flashinfer-prefill --no-run > "$S/build-tests.log" 2>&1
    rc=$?; log "BUILD tests --no-run rc=$rc"
    [ $rc = 0 ] || hold_queue "test build failed"
}
gtest() {  # gtest TAG TIMEOUT [ENV=VAL...] -- FILTER
    local tag=$1 to=$2; shift 2
    local envs=(); while [ "$1" != -- ]; do envs+=("$1"); shift; done; shift
    flock /tmp/ds4-gpu-job.lock env "${envs[@]}" timeout "$to" env -u SHELLOPTS bash tools/test_gpu.sh "$1" -- --nocapture > "$S/T-$tag.log" 2>&1
    local rc=$?
    log "T $tag rc=$rc $(grep -E '^test result|panicked|mismatch' "$S/T-$tag.log" | tail -4 | tr '\n' ' ')"
    echo "$tag $rc" >> "$S/T-results.txt"
    xid_ok "after T $tag"
    return $rc
}
gputests() {
    wait_idle; lock
    log "T: stopping production (tools/ww down)"
    touch "$S/production-stopped"
    python3 tools/ww down >> "$S/run.log" 2>&1
    sleep 5
    local fail=0
    gtest kernels 1500 -- cuda_decode_fuse_kernels || fail=1
    gtest tp-push 1800 -- cuda_hop_fusion_tp_wire_matches_copy || fail=1
    gtest tp-direct 1800 WW_HOP_FUSION_TP_RETURN=direct -- cuda_hop_fusion_tp_wire_matches_copy || fail=1
    gtest collect 1500 -- cuda_hop_fusion_collect_matches_copy || fail=1
    # end to end: production decode path (production.env's WW_*, as tools/test_gpu.sh documents)
    local penv; penv=$(grep -E '^WW_' benchmarks/harness/production.env | grep -vE '^WW_(COLD_PLAN|SWAP_DIR|PREFIX_DIR)=' | xargs)
    # shellcheck disable=SC2086
    gtest identity 3600 $penv -- cuda_decode_fuse_identity || fail=1
    [ $fail = 0 ] || hold_queue "a GPU gate failed (T-results.txt)"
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
    case $st in
        BUILD) build ;;
        T) gputests ;;
        S) boot S "WW_DECODE_FUSE=prep,hop,entry" cold c6 F1:WW_DECODE_FUSE=prep,hop,entry F2:WW_DECODE_FUSE=prep,hop,entry
           env -u SHELLOPTS bash "$S/hold_s.sh" "$S/S" > "$S/S.hold.out" 2>&1; finish S $? ;;
        V) boot V "WW_PREFIX_TURN_STEPS=1" cold c1,plan1 C A:WW_DECODE_FUSE=prep,hop,entry C
           env -u SHELLOPTS bash "$S/hold_v.sh" "$S/V" > "$S/V.hold.out" 2>&1; finish V $? ;;
        UP) restore ;;
        END) break ;;
        *) log "unknown stage $st" ;;
    esac
done
log "session loop done"
# ---- Part 2 (appended while running; bash reads it after the first loop ends, still under the build lock) ----
# Stages from $S/queue2: MERGE (origin/main into session/ab-20261213), BUILD2 (white-whale:bccab1e8, image only),
# G2 (G-0 on it: cold prime, harness arms C P:WW_PREFIX_RESTORE_DIRECT=1,WW_PREFIX_QUEUE_PIN=1 C, phases c1,plan1),
# RC*/RD*/RQ* (context-restore round 3 arms, held cold boots PRIME=none, hold_arm.sh), SH (run $S/stage.sh: any
# extra step written later, e.g. the roll), UP, END.
IMG2=${IMG2:-white-whale:bccab1e8}
merge_main() {
    git fetch -q origin >> "$S/merge.log" 2>&1
    if git merge --no-edit origin/main >> "$S/merge.log" 2>&1; then log "MERGE ok: HEAD $(git rev-parse --short HEAD)"
    else git merge --abort >> "$S/merge.log" 2>&1; : > "$S/queue2"; touch "$S/ATTENTION"; log "ATTENTION: merge conflict (aborted; queue2 cleared)"; fi
}
build2() {
    log "BUILD2: deploy/build-image.sh host $IMG2 (HEAD $(git rev-parse --short HEAD))"
    CARGO_BUILD_JOBS=8 nice -n 10 env -u SHELLOPTS bash deploy/build-image.sh host "$IMG2" > "$S/build2.log" 2>&1
    local rc=$?; log "BUILD2 rc=$rc; $(docker image inspect --format '{{.Id}}' "$IMG2" 2>&1 | cut -c1-40)"
    [ $rc = 0 ] || { : > "$S/queue2"; touch "$S/ATTENTION"; log "ATTENTION: BUILD2 failed (step 5 skipped; queue2 cleared)"; }
}
g2() {
    wait_idle; lock
    log "G2: G-0 on $IMG2"
    WW_IMAGE=$IMG2 STOP_PRODUCTION=1 PRIME=cold PHASES=c1,plan1 NO_RESTORE=1 WW_BENCH_OUT=$S/G2 WW_SESSION_DIR=$S \
        env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh C P:WW_PREFIX_RESTORE_DIRECT=1,WW_PREFIX_QUEUE_PIN=1 C > "$S/G2.out" 2>&1 < /dev/null
    local rc=$?; log "G2 rc=$rc $(grep -E 'verdict|hash|FAULT' "$S/G2/bracket.txt" 2>/dev/null | head -5 | tr '\n' ' ' | cut -c1-400)"
    docker run --rm -v "$S/G2:/d" alpine rm -rf /d/prefix-scratch >> "$S/run.log" 2>&1
    xid_ok "after G2"
    [ $rc = 0 ] || { : > "$S/queue2"; touch "$S/ATTENTION"; log "ATTENTION: G2 rc=$rc (queue2 cleared)"; }
}
rarm() {
    local st=$1 env="WW_TIMING_RESTORES=1"
    case $st in RD*) env="$env WW_PREFIX_RESTORE_DIRECT=1" ;; RQ*) env="$env WW_PREFIX_RESTORE_DIRECT=1 WW_PREFIX_QUEUE_PIN=1" ;; esac
    IMG=$IMG2 boot "$st" "$env" none c6,c1,25k
    env -u SHELLOPTS bash "$S/hold_arm.sh" "$S/$st" "$st" > "$S/$st.hold.out" 2>&1
    local rc=$?
    for _ in $(seq 1 120); do [ -e "$S/$st/DONE" ] && break; sleep 10; done
    log "$st: hold rc=$rc, harness rc=$(cat "$S/$st/DONE" 2>/dev/null); Xid $(xid)"
    docker run --rm -v "$S/$st:/d" alpine rm -rf /d/prefix-scratch >> "$S/run.log" 2>&1
    log "$st: /home free $(df -h --output=avail /home | tail -1)"
    xid_ok "after $st"
    [ $rc = 0 ] || { : > "$S/queue2"; touch "$S/ATTENTION"; log "ATTENTION: $st hold rc=$rc (queue2 cleared)"; }
}
idle=0
log "part 2 start"
while :; do
    st=$(head -1 "$S/queue2" 2>/dev/null)
    if [ -z "$st" ]; then
        [ $idle = 0 ] && log "queue2 empty: waiting (up to ${IDLE_MAX}s)"
        sleep 15; idle=$((idle + 15))
        [ $idle = 120 ] && restore
        [ $idle -ge "$IDLE_MAX" ] && { log "queue2 idle timeout"; break; }
        continue
    fi
    idle=0
    sed -i 1d "$S/queue2"
    log "stage2 $st"
    case $st in
        MERGE) merge_main ;;
        BUILD2) build2 ;;
        G2) g2 ;;
        RC*|RD*|RQ*) rarm "$st" ;;
        SH) env -u SHELLOPTS bash "$S/stage.sh" >> "$S/stage.out" 2>&1; log "SH rc=$?"; xid_ok "after SH" ;;
        UP) restore ;;
        END) break ;;
        *) log "unknown stage2 $st" ;;
    esac
done
log "part 2 done"
