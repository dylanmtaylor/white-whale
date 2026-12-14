#!/bin/bash
# Session AC stage runner for session.sh's `SH` stage (runs under the session's build lock). Pops the first line of
# $S/queue3 and runs it (step 5, resident dispatch, after the coordinator's message that it is merged):
#   MERGE      git fetch + merge --no-edit origin/main (adeeecf6, a fast-forward of a6c60726)
#   CARGOTEST  cargo test --release --locked --features recipe-prefill,flashinfer-prefill (the merge was never compiled)
#   BUILD2     image white-whale:adeeecf (explicit tag)
#   GT         GPU gates 1-3 (tools/test_gpu.sh, production stopped): kernels (premise), padding cost, identity with
#              forced misses (production.env WW_* + WW_COLD_PLAN=plans/cold-local.json)
#   R          boot R on adeeecf: PRIME=cold, harness arms C D C (phases c6, c1, plan1), then hold_r.sh (C6 stress)
#   ROLL       production roll (tags, rotation sync, restart, verify)
# A failure clears queue3 and touches ATTENTION.
cd /home/theo/llm/white-whale || exit 2
S=$PWD/benchmarks/results/agents/session-ac-20261213
IMG2=white-whale:adeeecf
X0=519
log() { echo "$(date -Is) [stage.sh] $*" >> "$S/run.log"; }
xid() { journalctl -k -b 2>/dev/null | grep -ci xid || true; }
stop_all() { : > "$S/queue3"; touch "$S/ATTENTION"; log "ATTENTION: $1 (queue3 cleared)"; exit 4; }
wait_idle() {
    docker ps --format '{{.Names}}' | grep -qx white-whale || return 0
    for _ in $(seq 1 60); do python3 -I "$S/idle_check.py" >> "$S/idle.log" 2>&1 && return 0; sleep 30; done
    stop_all "production busy for 30 min"
}
lock() { for _ in $(seq 1 360); do flock -n /tmp/ds4-gpu-job.lock true && return 0; sleep 5; done; stop_all "GPU lock busy 30 min"; }
boot() {
    local name=$1 env=$2 prime=$3 phases=$4; shift 4
    wait_idle; lock
    log "boot $name image=$IMG2 prime=$prime phases=$phases BOOT_ENV=[$env] arms=[$*]; /home free $(df -h --output=avail /home | tail -1)"
    WW_IMAGE=$IMG2 STOP_PRODUCTION=1 HOLD=1 PRIME=$prime NO_RESTORE=1 RESTORE_IF_EXPIRED=1 HOLD_MAX_S=12000 \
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
    [ "$(xid)" = $X0 ] || stop_all "Xid changed ($X0 -> $(xid)) after $name"
    [ "$rc" = 0 ] || stop_all "$name hold rc=$rc"
}
gtest() {  # gtest TAG TIMEOUT [ENV=VAL...] -- FILTER
    local tag=$1 to=$2; shift 2
    local envs=(); while [ "$1" != -- ]; do envs+=("$1"); shift; done; shift
    flock /tmp/ds4-gpu-job.lock env "${envs[@]}" timeout "$to" env -u SHELLOPTS bash tools/test_gpu.sh "$1" -- --nocapture > "$S/T-$tag.log" 2>&1
    local rc=$?
    log "T $tag rc=$rc $(grep -E '^test result: ok. 1|^test result: FAILED|panicked|mismatch' "$S/T-$tag.log" | tail -3 | tr '\n' ' ')"
    echo "$tag $rc" >> "$S/T-results.txt"
    [ "$(xid)" = $X0 ] || stop_all "Xid changed ($X0 -> $(xid)) after T $tag"
    return $rc
}
st=$(head -1 "$S/queue3" 2>/dev/null); sed -i 1d "$S/queue3"
log "stage $st"
[ "$(xid)" = $X0 ] || stop_all "Xid not $X0 before $st"
case $st in
    MERGE)
        git fetch -q origin >> "$S/merge.log" 2>&1
        if git merge --no-edit origin/main >> "$S/merge.log" 2>&1; then log "MERGE ok: HEAD $(git rev-parse --short HEAD)"
        else git merge --abort >> "$S/merge.log" 2>&1; stop_all "merge conflict (aborted)"; fi ;;
    CARGOTEST)
        log "CARGOTEST start (HEAD $(git rev-parse --short HEAD))"
        CARGO_BUILD_JOBS=8 nice -n 10 cargo test --release --locked --features recipe-prefill,flashinfer-prefill > "$S/cargo-test.log" 2>&1
        rc=$?; log "CARGOTEST rc=$rc $(grep -E '^test result' "$S/cargo-test.log" | tr '\n' ' ' | cut -c1-500)"
        [ $rc = 0 ] || stop_all "cargo test failed (step 5 stopped)" ;;
    BUILD2)
        log "BUILD2: deploy/build-image.sh host $IMG2 (HEAD $(git rev-parse --short HEAD))"
        CARGO_BUILD_JOBS=8 nice -n 10 env -u SHELLOPTS bash deploy/build-image.sh host "$IMG2" > "$S/build2.log" 2>&1
        rc=$?; log "BUILD2 rc=$rc; $(docker image inspect --format '{{.Id}} {{index .Config.Labels "org.opencontainers.image.revision"}}' "$IMG2" 2>&1 | cut -c1-90)"
        [ $rc = 0 ] || stop_all "BUILD2 failed" ;;
    GT)
        wait_idle; lock
        log "GT: stopping production (tools/ww down)"
        touch "$S/production-stopped"
        python3 tools/ww down >> "$S/run.log" 2>&1
        sleep 5
        gtest rd-kernels 1500 -- cuda_resident_dispatch_kernels || stop_all "premise test failed: path stays off, rest of step 5 skipped"
        gtest rd-padding 1500 -- cuda_resident_dispatch_padding_cost || stop_all "padding test failed"
        pc=$(grep -E 'padding cost: parity +0 tokens 3:' "$S/T-rd-padding.log" | tail -1 | grep -oE '[+-][0-9.]+ us$' | tr -d '+ us')
        log "padding cost at 3 tokens parity 0: ${pc:-?} us per pass"
        python3 -c "import sys; sys.exit(0 if float('${pc:-99}') <= 4 else 1)" || stop_all "padding cost ${pc:-?} us > 4 us per pass (plan step 1 stop rule)"
        penv=$(grep -E '^WW_' benchmarks/harness/production.env | grep -vE '^WW_(COLD_PLAN|SWAP_DIR|PREFIX_DIR)=' | xargs)
        # shellcheck disable=SC2086
        gtest rd-identity 3600 $penv WW_COLD_PLAN=$PWD/plans/cold-local.json -- cuda_resident_dispatch_identity || stop_all "identity test failed (defect)" ;;
    R)
        boot R "" cold c6,c1,plan1 C D:WW_RESIDENT_DISPATCH=1 C
        env -u SHELLOPTS bash "$S/hold_r.sh" "$S/R" > "$S/R.hold.out" 2>&1; finish R $? ;;
    ROLL)
        IMGR=$(cat "$S/roll.image"); log "ROLL to $IMGR"
        { docker tag "$IMGR" white-whale:latest && docker tag "$IMGR" ds4-flash-rs:ww-env-latest; } >> "$S/roll.log" 2>&1 || stop_all "tagging failed"
        (cd /home/theo/llm/model-cli && go run . sync) >> "$S/roll.log" 2>&1 || stop_all "model-cli sync failed"
        wait_idle
        { model-cli stop; model-cli switch white-whale; } >> "$S/roll.log" 2>&1
        for _ in $(seq 1 90); do [ "$(curl -s -o /dev/null -w '%{http_code}' -m 5 http://127.0.0.1:8001/health)" = 200 ] && break; sleep 10; done
        log "ROLL: health $(curl -s -o /dev/null -w '%{http_code}' -m 5 http://127.0.0.1:8001/health); $(docker ps --format '{{.Names}} {{.Image}} {{.Status}}' | grep '^white-whale ')" ;;
    "") log "queue3 empty" ;;
    *) log "unknown stage3 $st" ;;
esac
