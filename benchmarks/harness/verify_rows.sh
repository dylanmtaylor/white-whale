#!/bin/bash
# verify_rows.sh [--dry-run]
# Verify-row cost bracket (plans/verify-row-cost-bracket.md), unattended. WW_CONFIDENCE_POLICY_SOLO is boot-only, so
# every arm is a COLD boot of WW_IMAGE (fresh, empty private prefix tier; lib.sh server_up) with WW_STEP_TIMING=1.
#
#   ARMS="NAME=SPEC@MODE ..."  SPEC: `prod` (no solo override: production policy) or a policy side (cap:5,
#     fixed:0.4+survival:0.2+cap:5, ...) passed as WW_CONFIDENCE_POLICY_SOLO. MODE:
#       g  greedy planning C1 (identity gate: sha must start with GREEDY_REF, default 61da3309f2d4 (1214)), with a /metrics
#          poller (every 5 s: step_time_ms ring, totals)
#       f  g, then planning C1 T 1 --seed-base 1000 and 20261210, default C1 T 1 --seed-base 20261210, planning C3 T 1
#          --seed-base 1000 (SKIP_C3=1 / SKIP_DEFAULT=1 drop those)
#       n  nsys attribution: boot under nsys.yml with WW_NVTX=1, start greedy planning C1, wait until the first task
#          decodes NSYS_AFTER_TOKENS (default 3000) tokens, capture NSYS_DUR (default 4) s, stop the client; export
#          sqlite and run analysis/nsys_families.py. Never a speed number. NSYS_APP_ARGS (space-separated, e.g.
#          "--temperature 1 --seed-base 1000") is appended to that app_build.py command: a T 1 capture.
# Faults: a greedy hash difference, an Xid change or a fatal engine line stops the session (FAULT). Production is
# restored at exit whenever it is down (lib.sh restore_at_exit; NO_RESTORE=1 skips); the last line is
# `production: up|DOWN`. Environment: WW_IMAGE (required), WW_BENCH_OUT, STOP_PRODUCTION=1 (when production is up),
# WW_GPU_LOCK. Run with `env -u SHELLOPTS bash`. Never uses pkill.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
# shellcheck source=../../tools/ww_env.sh
source "$ROOT/tools/ww_env.sh"; ww_env_import
die() { echo "verify_rows: $*" >&2; exit 2; }
MODE=real
case ${1:-} in --dry-run) MODE=dry; shift ;; -h|--help) sed -n '2,19p' "$0"; exit 0 ;; esac
ARMS=${ARMS:-P=prod@f K5=cap:5@f}
GREEDY_REF=${GREEDY_REF:-61da3309f2d4}  # the 1214 pack (2026-12-14); 1017: 2bb91304ddcd
ts=$(date +%Y%m%d-%H%M%S)
OUT=${WW_BENCH_OUT:-$ROOT/benchmarks/results/agents/verify-rows-$ts}
if [ $MODE = dry ]; then
    echo "verify-rows: image ${WW_IMAGE:-<WW_IMAGE>}, out $OUT"
    for a in $ARMS; do echo "  ${a%%=*}: solo=${a#*=}"; done
    exit 0
fi
[ -n "${WW_IMAGE:-}" ] || die "set WW_IMAGE"
docker image inspect "$WW_IMAGE" >/dev/null 2>&1 || die "image $WW_IMAGE not found"
mkdir -p "$OUT" && OUT=$(cd "$OUT" && pwd) || die "cannot create $OUT"
export WW_BENCH_OUT=$OUT
# shellcheck source=lib.sh
source "$HERE/lib.sh"
gpu_lock_take || exit 75   # lib.sh: the GPU job lock for the whole session
require_ww_image "$WW_IMAGE" || exit 2
docker ps -q -f "name=^$SERVICE\$" | grep -q . && die "a harness engine ($SERVICE) is already running"
prod_up=0; production_running && prod_up=1
[ $prod_up = 1 ] && [ "${STOP_PRODUCTION:-0}" != 1 ] && die "production is up: rerun with STOP_PRODUCTION=1"
load_key || exit 1
PYG=(python3 -I "$HERE/prefix_grid.py")
APP=(python3 -I "$ROOT/tools/app_build.py" --base "$BASE" --log-cmd "docker logs -t --since {since} $SERVICE")
{ echo "start=$(date -Is)"; echo "image=$WW_IMAGE"
  echo "image_id=$(docker image inspect "$WW_IMAGE" --format '{{.Id}}')"
  echo "revision=$(docker image inspect "$WW_IMAGE" --format '{{index .Config.Labels "org.opencontainers.image.revision"}}')"
  echo "arms=$ARMS"; echo "prod_up=$prod_up"; echo "xid_before=$(xid_count)"; } > "$OUT/session.meta"
note() { echo "$(date -Is) $*" | tee -a "$OUT/runner.log"; }
POLLER=""
on_exit() {
    local rc=$?
    trap - EXIT; trap '' INT TERM HUP
    [ -n "$POLLER" ] && kill "$POLLER" 2>/dev/null
    docker ps -aq -f "name=^$SERVICE\$" | grep -q . && server_down
    { echo "xid_after=$(xid_count)"; echo "end=$(date -Is)"; echo "rc=$rc"; } >> "$OUT/session.meta"
    restore_at_exit || note "RESTORE FAILED"   # lib.sh: the end-of-run rule, decision in restore.log
    rm -rf "$OUT/prefix-scratch"
    auth_cleanup
    production_postcheck
    echo "$rc" > "$OUT/DONE"; exit "$rc"
}
trap on_exit EXIT; HARNESS_RESTORE_ARMED=1   # lib.sh server_up: this handler applies the restore rule
auth_header_file || exit 1  # tools/ww_env.sh (via lib.sh): the key for ww_curl, never on a command line
trap 'exit 130' INT TERM HUP
metrics() { ww_curl -s -m 20 "$BASE/metrics"; }
poller() { # poller FILE: compact /metrics samples every 5 s
    while true; do
        metrics | python3 -I -c 'import json,sys,time
m=json.load(sys.stdin); s=m.get("step_time_ms") or {}
print(json.dumps(dict(t=time.time(), step=s, generated=m.get("generated_tokens"), steps=m.get("batch_steps"),
  proposed=m.get("draft_proposed"), accepted=m.get("draft_accepted"))))' >> "$1" 2>/dev/null
        sleep 5
    done
}
warmup() {
    ww_curl -s -m 900 -H 'Content-Type: application/json' "$BASE/v1/chat/completions" \
        -d '{"model":"DeepSeek V4.1 Flash","max_tokens":64,"temperature":0,"messages":[{"role":"user","content":"Write a Python function that reverses a string."}]}' > "$1"
}
boot() { # boot NAME SPEC [ENV=VAL...]
    local name=$1 spec=$2 d="$OUT/$1"; shift 2; mkdir -p "$d"
    # apply_env exports every ENV=VAL into this shell: drop the previous arm's settings, or a `prod` arm after a
    # cap arm would boot with the cap (session H's first P boot did: it ran cap:2).
    unset WW_CONFIDENCE_POLICY_SOLO WW_NVTX
    local env=(WW_STEP_TIMING=1 "$@"); [ "$spec" = prod ] || env+=("WW_CONFIDENCE_POLICY_SOLO=$spec")
    local t0; t0=$(date +%s)
    { echo "env=${env[*]}"; echo "xid_before=$(xid_count)"; echo "boot_start=$(date -Is)"; } > "$d/meta"
    note "$name: boot (${env[*]})"
    server_up "${env[@]}" || { echo "boot=failed" >> "$d/meta"; return 1; }
    echo "boot_s=$(( $(date +%s) - t0 ))" >> "$d/meta"
    docker exec "$SERVICE" env | grep -E '^CUDA_|^WW_' | sort > "$d/env"
    local line; line=$(docker logs "$SERVICE" 2>&1 | grep -m1 '^confidence policy' || true)
    echo "policy_line=$line" >> "$d/meta"
    local want=${spec/#prod/fixed:0.4+survival:0.2}
    [[ $line == *"(solo steps: $want;"* ]] || { note "$name: policy line does not show solo $want"; echo "rc=policy" >> "$d/meta"; return 3; }
    return 0
}
finish() { # finish NAME RC
    local name=$1 rc=$2 d="$OUT/$1"
    docker logs -t "$SERVICE" > "$d/server.log" 2>&1
    server_down
    local xa fatal xb; xa=$(xid_count); fatal=$("${PYG[@]}" scan "$d/server.log"); gzip -f "$d/server.log"
    { echo "xid_after=$xa"; echo "fatal=$fatal"; echo "rc=$rc"; echo "end=$(date -Is)"; } >> "$d/meta"
    rm -rf "$OUT/prefix-scratch"/*
    xb=$(sed -n 's/^xid_before=//p' "$d/meta" | head -1)
    if [ "$xa" != "$xb" ] || [ "$fatal" != 0 ]; then note "$name: STOP (Xid $xb -> $xa, $fatal fatal)"; touch "$OUT/FAULT"; return 1; fi
    [ "$rc" = 0 ] || { note "$name: STOP (rc $rc)"; touch "$OUT/FAULT"; return 1; }
    return 0
}
client() { # client DIR TAG CMD...
    local d=$1 tag=$2; shift 2; local r=0
    metrics > "$d/metrics-$tag-before.json"
    measure_begin "$(basename "$d"):$tag"   # lib.sh: timed window (tools/ww_build.sh freezes builds)
    timeout 5400 "$@" > "$d/$tag.jsonl" 2> "$d/$tag.err" || r=$?
    measure_end
    metrics > "$d/metrics-$tag-after.json"
    echo "${tag}_rc=$r" >> "$d/meta"; note "$(basename "$d") $tag rc=$r"; return $r
}
greedy() { # greedy DIR: planning C1 greedy + poller + identity gate
    local d=$1 r=0 sha
    harness_bg poller "$d/poll-greedy.jsonl"; POLLER=$HARNESS_BG_PID   # lib.sh: without the lock descriptor
    client "$d" greedy "${APP[@]}" --tasks planning --transcripts "$d/transcripts-greedy" || r=$?
    kill "$POLLER" 2>/dev/null; wait "$POLLER" 2>/dev/null; POLLER=""
    [ $r = 0 ] || return $r
    sha=$(tail -1 "$d/greedy.jsonl" | python3 -I -c 'import json,sys; print(json.load(sys.stdin).get("sha256",""))')
    echo "greedy_sha=$sha" >> "$d/meta"
    [[ $sha == "$GREEDY_REF"* ]] || { note "$(basename "$d"): GREEDY HASH ${sha:0:12} != $GREEDY_REF"; touch "$OUT/HASH-MISMATCH"; return 4; }
    note "$(basename "$d"): greedy sha ${sha:0:12} ok"
}
run_arm() { # run_arm NAME SPEC MODE
    local name=$1 spec=$2 mode=$3 d="$OUT/$1" rc=0
    boot "$name" "$spec" || rc=$?
    if [ $rc = 0 ]; then
        warmup "$d/warmup.json"
        greedy "$d" || rc=$?
        if [ $rc = 0 ] && [ "$mode" = f ]; then
            client "$d" p1-s1000 "${APP[@]}" --tasks planning --temperature 1 --seed-base 1000 || rc=$?
            client "$d" p1-s20261210 "${APP[@]}" --tasks planning --temperature 1 --seed-base 20261210 || rc=$?
            [ "${SKIP_DEFAULT:-0}" = 1 ] || client "$d" d1-s20261210 "${APP[@]}" --tasks default --temperature 1 --seed-base 20261210 || rc=$?
            [ "${SKIP_C3:-0}" = 1 ] || client "$d" p3-s1000 "${APP[@]}" --tasks planning --clients 3 --temperature 1 --seed-base 1000 || rc=$?
        fi
    fi
    finish "$name" "$rc"
}
run_nsys() { # run_nsys NAME SPEC: profiled boot, one short capture during greedy planning decode
    local name=$1 spec=$2 d="$OUT/$1" rc=0 i gen
    export WW_EXTRA_COMPOSE="-f $HERE/nsys.yml"
    boot "$name" "$spec" WW_NVTX=1 || rc=$?
    if [ $rc = 0 ]; then
        warmup "$d/warmup.json"
        metrics > "$d/metrics-nsys-before.json"
        local -a extra=()
        read -r -a extra <<< "${NSYS_APP_ARGS:-}"
        # the whole capture (client start to nsys stop) is one timed window: the trace's kernel times are results
        measure_begin "$name:nsys"
        "${APP[@]}" --tasks planning "${extra[@]}" > "$d/greedy-partial.jsonl" 2> "$d/greedy-partial.err" & local cl=$!
        local g0; g0=$(metrics | python3 -I -c 'import json,sys; print(json.load(sys.stdin)["generated_tokens"])')
        for i in $(seq 1 120); do
            sleep 5
            gen=$(metrics | python3 -I -c 'import json,sys; print(json.load(sys.stdin)["generated_tokens"])')
            [ $((gen - g0)) -ge "${NSYS_AFTER_TOKENS:-3000}" ] && break
        done
        note "$name: capture at +$((gen - g0)) tokens"
        docker exec "$SERVICE" /opt/nsys/target-linux-x64/nsys start --session=ds4 --sample=none -o "/out/$name" --force-overwrite=true
        sleep "${NSYS_DUR:-4}"
        docker exec "$SERVICE" /opt/nsys/target-linux-x64/nsys stop --session=ds4 >/dev/null || rc=5
        metrics > "$d/metrics-nsys-after.json"
        kill "$cl" 2>/dev/null; wait "$cl" 2>/dev/null
        measure_end
    fi
    finish "$name" "$rc"; local f=$?
    unset WW_EXTRA_COMPOSE
    if [ -f "$OUT/$name.nsys-rep" ]; then
        nsys export -t sqlite -o "$OUT/$name.sqlite" --force-overwrite=true "$OUT/$name.nsys-rep" >/dev/null 2>&1
        python3 -I "$HERE/analysis/nsys_families.py" "$OUT/$name.sqlite" > "$d/families.txt" 2>&1 || true
    fi
    return $f
}
stop_production
for a in $ARMS; do
    name=${a%%=*}; rest=${a#*=}; spec=${rest%@*}; mode=${rest##*@}
    case $mode in
        g|f) run_arm "$name" "$spec" "$mode" || exit 1 ;;
        n) run_nsys "$name" "$spec" || exit 1 ;;
        *) die "unknown mode $mode in $a" ;;
    esac
done
exit 0
