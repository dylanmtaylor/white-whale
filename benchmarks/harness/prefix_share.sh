#!/bin/bash
# prefix_share.sh [--dry-run] [ENV=VAL...]
# The WW_PREFIX_SHARE bracket (plans/shared-prefix-bracket.md), unattended. WW_PREFIX_SHARE is boot-only, so every arm
# is a COLD boot of WW_IMAGE with a fresh, empty private prefix tier (lib.sh server_up empties $OUT/prefix-scratch).
#
#   Fixture arms (ARMS="L1 S1 S2 L2"; ARMS= runs none, likewise APP_ARMS=): L = WW_PREFIX_SHARE=0, S = WW_PREFIX_SHARE=1. Each: a 64-token warm-up request,
#     then tools/edit_scaling.py --clients 6 --waves 2 --vary 7 (wave 0 = six cold 25.6k edits sharing the module),
#     then --clients 1 --waves 2 --vary 7; /metrics before and after each client run.
#   App arms (APP_ARMS="AS AL"): S / L boot, warm-up, tools/app_build.py --clients 3 (v2 defaults, greedy, all five
#     tasks: distinct projects, share must not trigger), then --tasks planning --clients 3 --temperature 1
#     --seed-base 1000 (PLANNING=0 skips it).
#   Guard (GUARD=1): warm_bracket.sh C with PRIME=cold PHASES=$GUARD_PHASES (default c6,c1,25k,needle) on an S boot,
#     HOLD=1; while held, SHARED404=1 (default) sends six_streams.py --shared (six 404k prompts with one common
#     document, seed SHARED_SEED) for the share churn / RAM bound, /metrics before and after.
# Faults: an Xid change or a fatal engine line on any boot stops the session (FAULT). Production is restored at exit
# whenever it is down (lib.sh restore_at_exit; NO_RESTORE=1 skips); the last line is `production: up|DOWN`.
# Report: python3 benchmarks/harness/prefix_share_report.py --out <out> (run separately).
#
# Environment: WW_IMAGE (required), WW_BENCH_OUT (default benchmarks/results/agents/prefix-share-<timestamp>),
#   STOP_PRODUCTION=1 (required when production is up), WW_GPU_LOCK (default /tmp/ds4-gpu-job.lock). ENV=VAL arguments
#   reach every boot. Run with `env -u SHELLOPTS bash`. Never uses pkill.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
# shellcheck source=../../tools/ww_env.sh
source "$ROOT/tools/ww_env.sh"; ww_env_import
die() { echo "prefix_share: $*" >&2; exit 2; }
MODE=real
case ${1:-} in --dry-run) MODE=dry; shift ;; -h|--help) sed -n '2,22p' "$0"; exit 0 ;; esac
EXTRA=()
for a in "$@"; do
    case $a in *=*) EXTRA+=("$(ww_env_kv "$a")") ;; *) die "unknown argument $a (ENV=VAL only)" ;; esac
done
ARMS=${ARMS-L1 S1 S2 L2}; APP_ARMS=${APP_ARMS-AS AL}; GUARD=${GUARD:-1}; PLANNING=${PLANNING:-1}
GUARD_PHASES=${GUARD_PHASES:-c6,c1,25k,needle}; SHARED404=${SHARED404:-1}; SHARED_SEED=${SHARED_SEED:-20261211}
share_of() { case $1 in S*|AS) echo 1 ;; *) echo 0 ;; esac; }
ts=$(date +%Y%m%d-%H%M%S)
OUT=${WW_BENCH_OUT:-$ROOT/benchmarks/results/agents/prefix-share-$ts}
if [ $MODE = dry ]; then
    echo "prefix-share bracket: image ${WW_IMAGE:-<WW_IMAGE>}, out $OUT, extra ${EXTRA[*]:-(none)}"
    for a in $ARMS; do echo "  $a: cold boot WW_PREFIX_SHARE=$(share_of "$a"); warm-up; edit_scaling C6 then C1 (2 waves, vary 7)"; done
    for a in $APP_ARMS; do echo "  $a: cold boot WW_PREFIX_SHARE=$(share_of "$a"); warm-up; app_build --clients 3$([ "$PLANNING" = 1 ] && echo '; planning C3 T=1 seed-base 1000')"; done
    [ "$GUARD" = 1 ] && echo "  guard-S: warm_bracket.sh C PRIME=cold PHASES=$GUARD_PHASES BOOT_ENV=WW_PREFIX_SHARE=1 HOLD=1$([ "$SHARED404" = 1 ] && echo "; six_streams --shared --seed $SHARED_SEED")"
    exit 0
fi
[ -n "${WW_IMAGE:-}" ] || die "set WW_IMAGE to the engine image under test"
docker image inspect "$WW_IMAGE" >/dev/null 2>&1 || die "image $WW_IMAGE not found"
mkdir -p "$OUT" && OUT=$(cd "$OUT" && pwd) || die "cannot create $OUT"
exec 9>"${WW_GPU_LOCK:-/tmp/ds4-gpu-job.lock}"
flock -n 9 || die "another GPU job holds the GPU lock"
export WW_BENCH_OUT=$OUT
# shellcheck source=lib.sh
source "$HERE/lib.sh"
require_ww_image "$WW_IMAGE" || exit 2
docker ps -q -f "name=^$SERVICE\$" | grep -q . && die "a harness engine ($SERVICE) is already running"
prod_up=0; production_running && prod_up=1
[ $prod_up = 1 ] && [ "${STOP_PRODUCTION:-0}" != 1 ] && die "production is up: rerun with STOP_PRODUCTION=1"
load_key || exit 1
PYG=(python3 -I "$HERE/prefix_grid.py")
UV="env -C $ROOT/tools uv run -q --with tokenizers==0.22.2 python"
{ echo "start=$(date -Is)"; echo "image=$WW_IMAGE"
  echo "image_id=$(docker image inspect "$WW_IMAGE" --format '{{.Id}}')"
  echo "revision=$(docker image inspect "$WW_IMAGE" --format '{{index .Config.Labels "org.opencontainers.image.revision"}}')"
  echo "arms=$ARMS $APP_ARMS guard=$GUARD"; echo "extra=${EXTRA[*]}"; echo "prod_up=$prod_up"; echo "xid_before=$(xid_count)"; } > "$OUT/session.meta"
note() { echo "$(date -Is) $*" | tee -a "$OUT/runner.log"; }
on_exit() {
    local rc=$?
    trap - EXIT; trap '' INT TERM HUP
    docker ps -aq -f "name=^$SERVICE\$" | grep -q . && server_down
    { echo "xid_after=$(xid_count)"; echo "end=$(date -Is)"; echo "rc=$rc"; } >> "$OUT/session.meta"
    restore_at_exit || note "RESTORE FAILED"   # lib.sh: the end-of-run rule, decision in restore.log
    rm -rf "$OUT/prefix-scratch" "$OUT/guard-S/prefix-scratch"
    auth_cleanup
    production_postcheck
    echo "$rc" > "$OUT/DONE"; exit "$rc"
}
trap on_exit EXIT; HARNESS_RESTORE_ARMED=1   # lib.sh server_up: this handler applies the restore rule
auth_header_file || exit 1  # tools/ww_env.sh (via lib.sh): the key for ww_curl, never on a command line
trap 'exit 130' INT TERM HUP
metrics() { ww_curl -s -m 20 "$BASE/metrics"; }
warmup() {
    ww_curl -s -m 900 -H 'Content-Type: application/json' "$BASE/v1/chat/completions" \
        -d '{"model":"DeepSeek V4.1 Flash","max_tokens":64,"temperature":0,"messages":[{"role":"user","content":"Write a Python function that reverses a string."}]}' > "$1"
}
boot() { # boot NAME SHARE: cold boot, fresh tier; checks the share boot line / metrics block
    local name=$1 v=$2 d="$OUT/$1"; mkdir -p "$d"
    local t0; t0=$(date +%s)
    { echo "env=WW_PREFIX_SHARE=$v ${EXTRA[*]}"; echo "xid_before=$(xid_count)"; echo "boot_start=$(date -Is)"; } > "$d/meta"
    note "$name: boot (WW_PREFIX_SHARE=$v)"
    server_up "WW_PREFIX_SHARE=$v" "${EXTRA[@]}" || { echo "boot=failed" >> "$d/meta"; return 1; }
    echo "boot_s=$(( $(date +%s) - t0 ))" >> "$d/meta"
    docker exec "$SERVICE" env | grep -E '^CUDA_|^WW_' | sort > "$d/env"
    local line; line=$(docker logs "$SERVICE" 2>&1 | grep -m1 '^prefix share: ' || true)
    echo "share_line=$line" >> "$d/meta"
    local active; active=$(metrics | python3 -c 'import json,sys; print((json.load(sys.stdin).get("prefix_share") or {}).get("active"))')
    echo "share_active=$active" >> "$d/meta"
    if [ "$v" = 1 ]; then [[ $line == "prefix share: on"* ]] && [ "$active" = True ] || { echo "rc=share-not-on" >> "$d/meta"; return 3; }
    else [ "$active" = True ] && { echo "rc=share-on-in-L" >> "$d/meta"; return 3; }; fi
    return 0
}
finish() { # finish NAME RC: save the log, stop, Xid + fatal lines; non-zero = stop the session
    local name=$1 rc=$2 d="$OUT/$1"
    docker logs -t "$SERVICE" > "$d/server.log" 2>&1
    grep -E 'prefix share|prefix tier=|prefix grid restore=' "$d/server.log" > "$d/share.log" || true
    server_down
    local xa fatal xb; xa=$(xid_count); fatal=$("${PYG[@]}" scan "$d/server.log"); gzip -f "$d/server.log"
    { echo "xid_after=$xa"; echo "fatal=$fatal"; echo "rc=$rc"; echo "end=$(date -Is)"; } >> "$d/meta"
    xb=$(sed -n 's/^xid_before=//p' "$d/meta" | head -1)
    if [ "$xa" != "$xb" ] || [ "$fatal" != 0 ]; then note "$name: STOP (Xid $xb -> $xa, $fatal fatal)"; touch "$OUT/FAULT"; return 1; fi
    [ "$rc" = 3 ] && { note "$name: precondition failed ($(grep -m1 '^share_line=' "$d/meta"))"; return 1; }
    return 0
}
client() { # client DIR TAG CMD...: metrics around one client run
    local d=$1 tag=$2; shift 2; local r=0
    metrics > "$d/metrics-$tag-before.json"
    measure_begin "$(basename "$d"):$tag"   # lib.sh: timed window (tools/ww_build.sh freezes builds)
    timeout 5400 "$@" > "$d/$tag.jsonl" 2> "$d/$tag.err" || r=$?
    measure_end
    metrics > "$d/metrics-$tag-after.json"
    echo "${tag}_rc=$r" >> "$d/meta"; note "$(basename "$d") $tag rc=$r"; return $r
}
run_fixture() {
    local name=$1 d="$OUT/$1" rc=0
    boot "$name" "$(share_of "$name")" || rc=$?
    if [ $rc = 0 ]; then
        warmup "$d/warmup.json"
        client "$d" c6 python3 -I "$ROOT/tools/edit_scaling.py" --base "$BASE" --clients 6 --waves 2 --vary 7 || rc=$?
        client "$d" c1 python3 -I "$ROOT/tools/edit_scaling.py" --base "$BASE" --clients 1 --waves 2 --vary 7 || rc=$?
    fi
    finish "$name" "$rc"
}
run_app() {
    local name=$1 d="$OUT/$1" rc=0
    boot "$name" "$(share_of "$name")" || rc=$?
    if [ $rc = 0 ]; then
        warmup "$d/warmup.json"
        client "$d" app python3 -I "$ROOT/tools/app_build.py" --base "$BASE" --clients 3 --transcripts "$d/transcripts" \
            --log-cmd "docker logs -t --since {since} $SERVICE" || rc=$?
        [ "$PLANNING" = 1 ] && { client "$d" planning python3 -I "$ROOT/tools/app_build.py" --base "$BASE" --tasks planning \
            --clients 3 --temperature 1 --seed-base 1000 --log-cmd "docker logs -t --since {since} $SERVICE" || rc=$?; }
    fi
    finish "$name" "$rc"
}
run_guard() {
    local d="$OUT/guard-S"; mkdir -p "$d"; local xb; xb=$(xid_count)
    note "guard-S: warm_bracket.sh C (PRIME=cold PHASES=$GUARD_PHASES WW_PREFIX_SHARE=1, HOLD=1)"
    WW_BENCH_OUT="$d" PRIME=cold PHASES="$GUARD_PHASES" BOOT_ENV="WW_PREFIX_SHARE=1${EXTRA[*]:+ ${EXTRA[*]}}" HOLD=1 \
        WW_GPU_LOCK="$OUT/guard.lock" NO_RESTORE=1 STOP_PRODUCTION=0 \
        env -u SHELLOPTS bash "$HERE/warm_bracket.sh" C > "$d/guard.out" 2>&1 & local wb=$!
    while kill -0 $wb 2>/dev/null && [ ! -e "$d/HOLDING" ]; do sleep 10; done
    if [ -e "$d/HOLDING" ]; then
        metrics > "$d/metrics-hold-start.json"
        if [ "$SHARED404" = 1 ]; then
            note "guard-S: six_streams --shared --seed $SHARED_SEED"
            local t; t=$(date +%s.%N)
            measure_begin guard-S:shared404   # also inside warm_bracket.sh's held window (HOLD_MEASURE=1)
            $UV six_streams.py --base "$BASE" --shared --seed "$SHARED_SEED" --input 404000 --output 128 --rounds 1 \
                > "$d/shared404.jsonl" 2> "$d/shared404.err"; echo "shared404_rc=$? wall_s=$(echo "$(date +%s.%N) - $t" | bc)" >> "$d/guard.meta.extra"
            measure_end
            metrics > "$d/metrics-hold-end.json"
        fi
        docker logs -t "$SERVICE" 2>&1 | grep -E 'prefix share|prefix tier=' > "$d/share.log" || true
        docker logs -t "$SERVICE" 2>&1 | gzip > "$d/server-hold.log.gz"
        touch "$d/RELEASE"
    fi
    wait $wb; local rc=$? xa; xa=$(xid_count)
    { echo "rc=$rc"; echo "xid_before=$xb"; echo "xid_after=$xa"; } > "$d/guard.meta"
    note "guard-S: rc=$rc"
    [ "$xa" = "$xb" ] || { note "guard-S: STOP (Xid $xb -> $xa)"; touch "$OUT/FAULT"; return 1; }
    return $rc
}
stop_production
for a in $ARMS; do run_fixture "$a" || exit 1; done
for a in $APP_ARMS; do run_app "$a" || exit 1; done
[ "$GUARD" = 1 ] && { run_guard || exit 1; }
exit 0
