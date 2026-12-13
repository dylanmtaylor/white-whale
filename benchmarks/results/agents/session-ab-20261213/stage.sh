#!/bin/bash
# Session AB stage runner for session.sh part 2's `SH` stage (runs under the session's build lock). Pops the first
# line of $S/queue3 and runs it:
#   S  forward-progress stress boot (plan decode-fuse.md step 1b): WW_DECODE_FUSE=prep,hop,entry from boot, cold
#      prime, harness arms C F2 (C = the boot values = all three groups on; the harness needs a C arm: the first S
#      attempt with F1 F2 was refused with "a warm bracket needs at least one control (C)"), phase c6; then hold_s.sh
#   V  bracket boot (plan step 2): PRIME=cold, BOOT_ENV WW_PREFIX_TURN_STEPS=1, harness arms C A C (c1, plan1), then
#      hold_v.sh
# A failure clears queue3 and queue2 and touches ATTENTION (session.sh then idles, restores production, exits).
cd /home/theo/llm/white-whale || exit 2
S=$PWD/benchmarks/results/agents/session-ab-20261213
IMG=white-whale:6d2b492
X0=519
log() { echo "$(date -Is) [stage.sh] $*" >> "$S/run.log"; }
xid() { journalctl -k -b 2>/dev/null | grep -ci xid || true; }
stop_all() { : > "$S/queue3"; : > "$S/queue2"; touch "$S/ATTENTION"; log "ATTENTION: $1 (queue2 and queue3 cleared)"; exit 4; }
wait_idle() {
    docker ps --format '{{.Names}}' | grep -qx white-whale || return 0
    for _ in $(seq 1 60); do python3 -I "$S/idle_check.py" >> "$S/idle.log" 2>&1 && return 0; sleep 30; done
    stop_all "production busy for 30 min"
}
lock() { for _ in $(seq 1 360); do flock -n /tmp/ds4-gpu-job.lock true && return 0; sleep 5; done; stop_all "GPU lock busy 30 min"; }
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
    [ "$(xid)" = $X0 ] || stop_all "Xid changed ($X0 -> $(xid)) after $name"
    [ "$rc" = 0 ] || stop_all "$name hold rc=$rc"
}
st=$(head -1 "$S/queue3" 2>/dev/null); sed -i 1d "$S/queue3"
log "stage $st"
[ "$(xid)" = $X0 ] || stop_all "Xid not $X0 before $st"
case $st in
    S) mv "$S/S" "$S/S-refused" 2>/dev/null; mv "$S/S.out" "$S/S-refused.out" 2>/dev/null; mv "$S/S.hold.out" "$S/S-refused.hold.out" 2>/dev/null
       boot S "WW_DECODE_FUSE=prep,hop,entry" cold c6 C F2:WW_DECODE_FUSE=prep,hop,entry
       env -u SHELLOPTS bash "$S/hold_s.sh" "$S/S" > "$S/S.hold.out" 2>&1; finish S $? ;;
    V) boot V "WW_PREFIX_TURN_STEPS=1" cold c1,plan1 C A:WW_DECODE_FUSE=prep,hop,entry C
       env -u SHELLOPTS bash "$S/hold_v.sh" "$S/V" > "$S/V.hold.out" 2>&1; finish V $? ;;
    RDH)   # round 3 diagnostic (one sample): D with WW_PREFIX_RESTORE_HASH_THREADS=2 at boot, after RD1's direct reads
           # took 0.22-12.2 s (C1 0.15-0.17 s) while the essays' waves decoded beside them; image bccab1e8
       IMG=white-whale:bccab1e8
       boot RDH "WW_TIMING_RESTORES=1 WW_PREFIX_RESTORE_DIRECT=1 WW_PREFIX_RESTORE_HASH_THREADS=2" none c6,c1,25k
       env -u SHELLOPTS bash "$S/hold_arm.sh" "$S/RDH" RDH > "$S/RDH.hold.out" 2>&1; finish RDH $? ;;
    ROLL)  # production roll (step 7): the promoted settings are already in the profile, production.env and the
           # workstation template; here: move the moving tags, sync the rotation tool, restart, verify.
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
