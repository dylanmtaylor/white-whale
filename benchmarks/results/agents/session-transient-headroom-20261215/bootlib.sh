# Session transient-headroom boot helpers (from session pack-1214-inv) (sourced by stage scripts; from session AD's session.sh boot()/finish()).
# boot NAME IMAGE BOOT_ENV PRIME PHASES ARMS...: warm_bracket.sh HOLD=1 in the background (inherits the session's GPU
# job lock fd), production stopped, NO_RESTORE=1 (the session driver restores at its end), RESTORE_IF_EXPIRED=1.
# Extra environment for the harness: BOOT_EXTRA="VAR=VAL ..." (e.g. WW_REF_RECORD=1).
S=/tmp/ww-hr/benchmarks/results/agents/session-transient-headroom-20261215
blog() { echo "$(date -Is) $*" >> "$S/run.log"; }
boot() {
    local name=$1 img=$2 env=$3 prime=$4 phases=$5; shift 5
    blog "boot $name image=$img prime=$prime phases=$phases BOOT_ENV=[$env] extra=[${BOOT_EXTRA:-}] arms=[$*]; /home free $(df -h --output=avail /home | tail -1)"
    ( cd /tmp/ww-hr && env ${BOOT_EXTRA:-} WW_RESTORE_CMD="env MODEL_CLI_NO_UPDATE=1 model-cli switch white-whale" WW_IMAGE="$img" STOP_PRODUCTION=1 HOLD=1 PRIME="$prime" NO_RESTORE=1 RESTORE_IF_EXPIRED=1 \
        HOLD_MAX_S=${HOLD_MAX_S:-14400} PHASES="$phases" BOOT_ENV="$env" WW_BENCH_OUT="$S/$name" WW_SESSION_DIR="$S" \
        setsid nohup env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh "$@" > "$S/$name.out" 2>&1 < /dev/null & )
    sleep 20
}
finish() {
    local name=$1 rc=$2
    for _ in $(seq 1 120); do [ -e "$S/$name/DONE" ] && break; sleep 10; done
    blog "$name: hold rc=$rc, harness rc=$(cat "$S/$name/DONE" 2>/dev/null); Xid $(journalctl -k -b 2>/dev/null | grep -ci xid)"
    du -sh "$S/$name/prefix-scratch" >> "$S/run.log" 2>&1
    docker run --rm -v "$S/$name:/d" alpine rm -rf /d/prefix-scratch >> "$S/run.log" 2>&1 || rm -rf "$S/$name/prefix-scratch"
    blog "$name: /home free $(df -h --output=avail /home | tail -1)"
    return "$rc"
}
