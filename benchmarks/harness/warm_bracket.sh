#!/bin/bash
# warm_bracket.sh [--dry-run | --mock] ARM...
# Warm bracket: ONE boot, ONE prime, then every arm flips runtime flags through POST /admin/flags on the same
# warm engine, drains, runs the decode phases and records per-arm metrics deltas, hashes, Xid, VRAM floor and
# fatal lines. Controls are interleaved as given. Only for runtime-switchable flags (GET /admin/flags `switchable`;
# README "Warm bracket mode", "Runtime arm vs boot arm").
#
# Arms (run order):  C                          control (POST /admin/flags/reset: boot-time values)
#                    NAME:FLAG=VAL[,FLAG=VAL]   reset, then set; VAL "" unsets; a token without '=' continues
#                                               the previous value (WW_UPLOAD_STREAM=attn,route)
#                    GATE:NAME:FLAG=VAL[,...]   not run warm: written into <out>/gate_cmds.sh (cold nsys gate)
#                    NAME@P1+P2:FLAG=VAL, C@P1   arm-scoped phases (a subset of PHASES): e.g. solo-only levers
#                                               S3@plan1:WW_CONFIDENCE_POLICY_SOLO=cap:3 with C@plan1 controls
#   recommended:     C X1:... X2:... C X3:... X4:... C
#   held engine:     HOLD=1 keeps it up; flip arms by hand with
#                    python3 -I benchmarks/harness/warm_bracket.py flip 'NAME:FLAG=VAL'   (or `flip C` = reset)
#
# Environment:
#   WW_IMAGE         engine image (required unless --mock); must serve /admin/flags (feature/runtime-flags)
#   PRIME=warm        persistent prefix tier: the prime restores the stored 404k prompts (cold the first time per
#                     tier); PRIME=cold: fresh, emptied tier (changes touching the prefill path). Prime time is
#                     recorded either way. PRIME=none (HOLD=1 only, no ARM arguments): boot with a fresh, emptied
#                     private tier and hold at once, no prime and no arms (a held cold boot for a driver's own
#                     clients, e.g. turn_ttft.sh); no report.
#   PREFIX_SCOPE=image  warm tier directory per image id ($PREFIX_ROOT/<image-id>); `shared` = one tier for every
#                     image (only when the prefill path is identical: the snapshot key covers prefill flags,
#                     chunk and checkpoint files, not the engine binary). PREFIX_DIR= overrides the directory.
#   PREFIX_ROOT       default ~/.cache/white-whale-bracket (an old ~/.cache/ds4-warm-bracket is moved there once)
#   PHASES=c6,c1,25k  any subset/order of pre (C6 warm-up pass after the flip, no verdict), c6 (404k coding,
#                     6 clients, --rounds 2), c1 (1 client, --rounds 2),
#                     25k (edit_scaling 6 clients, --waves 2 --vary 7), needle, app (app_build.py v2 defaults:
#                     40k history, 8,192 tokens, 0.5 s tool delay), app-short (pre-v2 quick settings),
#                     plan1 (ONE planning task of the app fixture: the shortest identity fixture, hash = identity)
#   BOOT_ENV="A=1 B=2"  extra session-wide boot env on top of production.env + WW_STEP_TIMING=1 WW_MOE_STATS=0
#                     WW_THINK_STYLE=none (identity pin)
#   CORES=1           GPU core dumps on (core-compose.yml); WATCHDOG=1 hang watchdog beside the boot
#                     (either one adds WW_FAULT_EXIT_SECONDS=0 to the session env: lib.sh HANG_CAPTURE_ENV)
#   STOP_PRODUCTION=1 required when production (WW_PROD_CONTAINER, default compose.yml's container_name white-whale; or the
#                     pre-rename dsv41-flash-rust) is up: it is stopped for the session (lib.sh stop_production: tools/ww
#                     down) and restored by the exit trap (restore_production: tools/ww up; NO_RESTORE=1 skips)
#   Restore rule (lib.sh restore_at_exit): at exit (normal, error or signal) production is restored whenever it is
#                     down on the production host (deploy/.env of WW_PROD_REPO, STOP_PRODUCTION=1, or a production stop
#                     earlier in the session: WW_SESSION_DIR marker), even if it was down at the start; NO_RESTORE=1
#                     never restores; RESTORE=always restores on any host. Decision and outcome: <out>/restore.log;
#                     the last output line is `production: up|DOWN` (tools/ww status). --dry-run / --mock leave
#                     production alone.
#   WT                checkout whose tools/ run the phases and that the gate script uses (default: this repo)
#   WW_BENCH_OUT     session directory (default benchmarks/results/agents/warm-<timestamp>; mock: /tmp/...)
#   PREFIX_KEEP=3     per-image tiers kept under PREFIX_ROOT (current one included; the engine caps each tier at
#                     64 GiB but not their sum, ~25 GB per image): older <16-hex> tier directories are deleted
#   WW_GPU_LOCK      lock file for "one GPU job at a time" (default /tmp/ds4-gpu-job.lock; lib.sh gpu_lock_take:
#                     held by another job: exit 75; a caller's inherited lock counts as held)
#   WW_BASE          engine URL (default http://127.0.0.1:$WW_PORT, WW_PORT default 8001; tests point it at a
#                     closed port)
#   WW_GPUS          the two inference GPUs (host indices or UUIDs, default 1,2): compose and the GPU-in-use check
#   WW_ENV_FILE      env file with the key and compose settings (default: the file deploy/.env names in its
#                     WW_ENV_FILE line, then deploy/.env; as lib.sh)
#   MOCK_ARGS         --mock only: extra mock_engine.py options (--conflict-once --step-timing-metrics ...)
#   HOLD=1            after the arms (rc 0 only): keep the engine up for manual work against $WW_BASE (T = 1 runs,
#                     pollers, ...): writes <out>/HOLDING and waits until <out>/RELEASE exists, the container dies or
#                     HOLD_MAX_S (default 21600) passes; then the report and the exit trap run as usual (production
#                     restored). The watchdog keeps running; Xid / fatal-line checks during the hold are the caller's.
#                     A hold that ends without RELEASE (timeout, container gone) writes <out>/HOLD-EXPIRED; with
#                     RESTORE_IF_EXPIRED=1 production is then restored even under NO_RESTORE=1 (an abandoned driver
#                     session does not leave production down).
#   HOLD_MEASURE=1    the whole hold is a timed window (lib.sh measure_begin: tools/ww_build.sh freezes builds), as
#                     the work done against a held engine is not known here. HOLD_MEASURE=0 for callers that mark their
#                     own windows (turn_ttft.sh boots): builds may then run between their client runs. The arms' phases
#                     are timed windows anyway (warm_bracket.py, except the prime, `pre` and `needle`).
# Run with `env -u SHELLOPTS bash warm_bracket.sh ...`. Never uses pkill.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
# shellcheck source=../../tools/ww_env.sh
source "$ROOT/tools/ww_env.sh"; ww_env_import  # legacy-prefix exports -> WW_*
PYW=(python3 -I "$HERE/warm_bracket.py")
SERVICE=white-whale-bench   # harness container (override.yml container_name); production is white-whale
usage() { sed -n '2,68p' "$0" >&2; exit "${1:-64}"; }
die() { echo "warm_bracket: $*" >&2; exit 2; }
MODE=real
while [ $# -gt 0 ]; do
    case $1 in
    --dry-run) MODE=dry; shift ;;
    --mock) MODE=mock; shift ;;
    -h|--help) usage 0 ;;
    --) shift; break ;;
    -*) echo "unknown option $1" >&2; usage ;;
    *) break ;;
    esac
done
export PHASES=${PHASES:-c6,c1,25k}
PRIME=${PRIME:-warm}
case $PRIME in warm|cold|none) ;; *) die "PRIME must be warm, cold or none" ;; esac
if [ "$PRIME" = none ]; then
    [ $# -eq 0 ] || die "PRIME=none takes no arms (a bare held cold boot)"
    [ "${HOLD:-0}" = 1 ] || die "PRIME=none needs HOLD=1 (nothing else would run)"
    [ $MODE = mock ] && die "PRIME=none has no mock mode"
else
    [ $# -gt 0 ] || usage
fi
# WW_THINK_STYLE=none: identity pin (lib.sh HARNESS_PINS; production injects the terse reasoning style, which changes
# the reference hashes). BOOT_ENV comes last, so BOOT_ENV="WW_THINK_STYLE=terse" boots a terse session.
# Hang capture (lib.sh HANG_CAPTURE_ENV, sourced further down; code review API pass 4, P1): with the hang watchdog or GPU
# cores on, WW_FAULT_EXIT_SECONDS=0 keeps a hung or faulted engine up (down, admissions refused) until the watchdog's
# capture or the teardown stops it. BOOT_ENV=WW_FAULT_EXIT_SECONDS=30 restores the engine's own exit.
HANG_ENV=; { [ "${WATCHDOG:-1}" = 1 ] || [ "${CORES:-1}" = 1 ]; } && HANG_ENV=" WW_FAULT_EXIT_SECONDS=0"
export SESSION_ENV="WW_STEP_TIMING=1 WW_MOE_STATS=0 WW_THINK_STYLE=none$HANG_ENV${BOOT_ENV:+ $BOOT_ENV}"
PREFIX_ROOT_DEFAULT=0; [ -n "${PREFIX_ROOT:-}" ] || PREFIX_ROOT_DEFAULT=1
PREFIX_ROOT=${PREFIX_ROOT:-$HOME/.cache/white-whale-bracket}
WT=${WT:-$ROOT}
BASE=${WW_BASE:-http://127.0.0.1:${WW_PORT:-8001}}
# test sandbox (tests/_sandbox.py): a default URL points at its stub server, never at a real engine
if [ -n "${WW_TEST_SANDBOX_BASE:-}" ] && [ -z "${WW_BASE:-}${WW_PORT:-}" ]; then BASE=$WW_TEST_SANDBOX_BASE; fi
ts=$(date +%Y%m%d-%H%M%S)
ENV_TXT=; while IFS= read -r f; do [ -f "$f" ] && ENV_TXT="--env-file $f $ENV_TXT"; done < <(ww_env_files)  # as lib.sh
COMPOSE_TXT="docker compose -p white-whale-bench $ENV_TXT-f compose.yml -f deploy/profiles/tp2-prefill.yml -f benchmarks/harness/override.yml$([ "${CORES:-1}" = 1 ] && echo " -f benchmarks/harness/core-compose.yml") up --no-build -d"

if [ "$PRIME" = none ]; then
    plan_json='{"arms": [], "phases": [], "warnings": []}'
else
    plan_json=$("${PYW[@]}" plan --phases "$PHASES" "$@") || exit 2
fi

# ------------------------------------------------------------------------------------------- dry run
if [ $MODE = dry ]; then
    OUT=${WW_BENCH_OUT:-$ROOT/benchmarks/results/agents/warm-$ts}
    if [ $PRIME = none ]; then
        echo "held cold boot: image ${WW_IMAGE:-<WW_IMAGE>}, out $OUT, fresh private tier $OUT/prefix-scratch"
        echo "  (cd $ROOT && WW_HOST_PREFIX_DIR=$OUT/prefix-scratch $COMPOSE_TXT)  session env: $SESSION_ENV"
        echo "  no prime, no arms; hold until $OUT/RELEASE (HOLD_MAX_S ${HOLD_MAX_S:-21600} s)"
        exit 0
    fi
    if [ $PRIME = cold ]; then P="$OUT/prefix-scratch"
    elif [ -n "${PREFIX_DIR:-}" ]; then P=$PREFIX_DIR
    elif [ "${PREFIX_SCOPE:-image}" = shared ]; then P="$PREFIX_ROOT/shared"
    else P="$PREFIX_ROOT/<image id of ${WW_IMAGE:-WW_IMAGE}>"; fi
    printf '%s\n' "$plan_json" | "${PYW[@]}" dry-run --plan - --out "$OUT" --image "${WW_IMAGE:-}" --prime "$PRIME" \
        --prefix-dir "$P" --compose "(cd $ROOT && WW_HOST_PREFIX_DIR=$P $COMPOSE_TXT)" --session-env "$SESSION_ENV" \
        --base "$BASE"
    exit 0
fi

# ---------------------------------------------------------------------------------------------- mock
if [ $MODE = mock ]; then
    OUT=${WW_BENCH_OUT:-/tmp/ds4-warm-mock-$ts}
    mkdir -p "$OUT" && OUT=$(cd "$OUT" && pwd) || die "cannot create $OUT"
    printf '%s\n' "$plan_json" > "$OUT/plan.json"
    P=${PREFIX_DIR:-$OUT/mock-prefix}
    [ $PRIME = cold ] && rm -rf "$P"
    mkdir -p "$P"
    export API_KEY=${MOCK_KEY:-mock-key-not-a-secret} WW_IMAGE=${WW_IMAGE:-mock-engine} BOOT_S=0
    rm -f "$OUT/mock.port"
    # shellcheck disable=SC2086
    python3 -I "$HERE/mock_engine.py" --key env:API_KEY --log "$OUT/mock-engine.log" --prefix-dir "$P" \
        --port-file "$OUT/mock.port" ${MOCK_ARGS:-} & MP=$!
    trap 'kill $MP 2>/dev/null; wait $MP 2>/dev/null' EXIT
    for _ in $(seq 1 100); do [ -s "$OUT/mock.port" ] && break; sleep 0.1; done
    [ -s "$OUT/mock.port" ] || die "mock engine did not start"
    BASE="http://127.0.0.1:$(cat "$OUT/mock.port")"
    "${PYW[@]}" run --backend mock --plan "$OUT/plan.json" --out "$OUT" --base "$BASE" --prime "$PRIME" \
        --prefix-dir "$P" --log-file "$OUT/mock-engine.log"
    rc=$?
    "${PYW[@]}" report --out "$OUT" --wt "$WT" --image "$WW_IMAGE"
    echo "session dir: $OUT (rc=$rc)"
    exit $rc
fi

# ---------------------------------------------------------------------------------------------- real
[ -n "${WW_IMAGE:-}" ] || die "set WW_IMAGE to the engine image under test"
command -v docker >/dev/null || die "docker not found"
command -v nvidia-smi >/dev/null || die "nvidia-smi not found (needed for the GPU-in-use check)"
docker image inspect "$WW_IMAGE" >/dev/null 2>&1 || die "image $WW_IMAGE not found (build it first)"
IMAGE_ID=$(docker image inspect "$WW_IMAGE" --format '{{.Id}}'); export IMAGE_ID
OUT=${WW_BENCH_OUT:-$ROOT/benchmarks/results/agents/warm-$ts}
mkdir -p "$OUT" && OUT=$(cd "$OUT" && pwd) || die "cannot create $OUT"
export WW_BENCH_OUT=$OUT
# shellcheck source=lib.sh
source "$HERE/lib.sh"
gpu_lock_take || exit 75   # lib.sh: the GPU job lock (reentrant: a caller's inherited lock counts), before any check
running() { docker ps -q -f "name=^$1\$" | grep -q .; }
# one-time move of the pre-rename warm-tier root (rename note, stage 3), under the GPU lock so no harness engine
# has a tier mounted; real runs only (dry/mock runs have no side effects)
OLD_PREFIX_ROOT=$HOME/.cache/ds4-warm-bracket
if [ $PREFIX_ROOT_DEFAULT = 1 ] && [ -d "$OLD_PREFIX_ROOT" ] && [ ! -e "$PREFIX_ROOT" ]; then
    mv "$OLD_PREFIX_ROOT" "$PREFIX_ROOT" && echo "warm_bracket: moved $OLD_PREFIX_ROOT to $PREFIX_ROOT (one-time rename)" >&2
fi
PROD=${WW_PROD_CONTAINER:-$(sed -n 's/^ *container_name: *\([^ #]*\).*/\1/p' "$ROOT/compose.yml" | head -1)}
PROD=${PROD:-white-whale}
# the pre-rename production container counts as production too (one release cycle, rename note stage 2)
PRODS=("$PROD"); [ "$PROD" = dsv41-flash-rust ] || PRODS+=(dsv41-flash-rust)
prod_running() { local c; for c in "${PRODS[@]}"; do running "$c" && return 0; done; return 1; }
running "$SERVICE" && die "a harness engine ($SERVICE) is already running: one GPU job at a time"
prod_up=0; prod_running && prod_up=1
if [ $prod_up = 1 ] && [ "${STOP_PRODUCTION:-0}" != 1 ]; then
    die "production ($PROD) is up. Rerun with STOP_PRODUCTION=1 to stop it for this session; the exit trap restores it"
fi
gpu_apps() { nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader -i "${WW_GPUS:-1,2}" 2>/dev/null; }
if [ $prod_up = 0 ]; then
    apps=$(gpu_apps)
    [ -z "$apps" ] || die "inference GPUs ${WW_GPUS:-1,2} are in use by: $apps"
fi
printf '%s\n' "$plan_json" > "$OUT/plan.json"
require_ww_image "$WW_IMAGE" || exit 2
load_key || exit 1

if [ $PRIME = cold ] || [ $PRIME = none ]; then
    P="$OUT/prefix-scratch"; rm -rf "${P:?}"/* "$P"/.cache.lock
elif [ -n "${PREFIX_DIR:-}" ]; then P=$PREFIX_DIR
elif [ "${PREFIX_SCOPE:-image}" = shared ]; then P="$PREFIX_ROOT/shared"
else P="$PREFIX_ROOT/$(echo "$IMAGE_ID" | sed 's/^sha256://' | cut -c1-16)"; fi
mkdir -p "$P" "$OUT/cores" && P=$(cd "$P" && pwd) || die "cannot create prefix tier $P"
if [ $PRIME = warm ] && [ -z "${PREFIX_DIR:-}" ] && [ "${PREFIX_SCOPE:-image}" != shared ]; then
    # per-image tiers: keep the PREFIX_KEEP most recently used (this one included); only <16-hex> directories
    touch "$P"
    find "$PREFIX_ROOT" -mindepth 1 -maxdepth 1 -type d -regextype posix-extended -regex '.*/[0-9a-f]{16}' \
        -printf '%T@ %p\n' | sort -rn | tail -n +$(( ${PREFIX_KEEP:-3} + 1 )) | cut -d' ' -f2- | while read -r old; do
        [ "$old" = "$P" ] && continue
        echo "$(date -Is) pruning old prefix tier $old ($(du -sh "$old" | cut -f1))" >> "$OUT/runner.log"
        rm -rf -- "$old"
    done
fi
rm -rf "$P/live"; rm -f "$P"/corepipe.* ; mv "$P"/core.* "$OUT/cores/" 2>/dev/null
PREFIX_KV_BEFORE="$(find "$P" -maxdepth 1 -name '*.kv' | wc -l) files, $(du -sb "$P" | cut -f1) bytes"; export PREFIX_KV_BEFORE
WD=; XB=$(xid_count); export XID_BEFORE=$XB
{ echo "start $(date -Is) image=$WW_IMAGE image_id=$IMAGE_ID prime=$PRIME prefix_dir=$P ($PREFIX_KV_BEFORE)"
  echo "phases=$PHASES session_env=$SESSION_ENV wt=$WT prod_up=$prod_up xid_before=$XB"; } > "$OUT/session.meta"

on_exit() {
    local rc=$?
    # ignore further Ctrl-C / TERM / HUP: a second Ctrl-C must not abort the teardown before production is restored
    trap - EXIT; trap '' INT TERM HUP
    [ -n "$WD" ] && kill "$WD" 2>/dev/null
    if docker ps -aq -f "name=^$SERVICE\$" | grep -q .; then
        docker logs -t "$SERVICE" > "$OUT/session.server.log" 2>&1
        server_down
        gzip -f "$OUT/session.server.log"
    fi
    mv "$P"/core.* "$OUT/cores/" 2>/dev/null; rm -f "$P"/corepipe.*
    ls -la "$P" > "$OUT/prefix.ls" 2>&1
    local xa; xa=$(xid_count)
    journalctl -k -b --no-pager 2>/dev/null | grep -i xid | tail -n $((xa - XB)) > "$OUT/session.xid"
    echo "xid_after=$xa cores=$(ls "$OUT/cores" | wc -l) rc=$rc end $(date -Is)" >> "$OUT/session.meta"
    # lib.sh restore_at_exit: restore whenever production is down on the production host (deploy/.env,
    # STOP_PRODUCTION=1 or a production stop earlier in this session), whatever its state at the start; NO_RESTORE=1
    # skips unless forced (RESTORE=always on any host; an expired hold with RESTORE_IF_EXPIRED=1)
    local force=""
    [ "${RESTORE:-}" = always ] && [ "${NO_RESTORE:-0}" != 1 ] && force="RESTORE=always"
    [ -e "$OUT/HOLD-EXPIRED" ] && [ "${RESTORE_IF_EXPIRED:-0}" = 1 ] && force="hold expired, RESTORE_IF_EXPIRED=1"
    if ! prod_running; then echo "$(date -Is) end of run: production down; restore rule in restore.log" >> "$OUT/runner.log"; fi
    restore_at_exit "$force"
    prod_running && echo "$(date -Is) production: $(docker ps --format '{{.Names}} {{.Image}}' | grep -E "^($PROD|dsv41-flash-rust) ")" >> "$OUT/runner.log"
    production_postcheck
    echo "$rc" > "$OUT/DONE"
    exit "$rc"
}
trap on_exit EXIT; HARNESS_RESTORE_ARMED=1   # lib.sh server_up: this handler applies the restore rule
trap 'exit 130' INT TERM HUP

read -r -a SE <<< "$SESSION_ENV"
apply_env "${SE[@]}"
export WW_HOST_PREFIX_DIR="$P"
[ "${CORES:-1}" = 1 ] && export WW_EXTRA_COMPOSE="-f $HERE/core-compose.yml"
[ $prod_up = 1 ] && stop_production   # lib.sh: tools/ww down, then docker stop + rm of any production container left
compose down --timeout 240 >/dev/null 2>&1
for _ in $(seq 1 30); do apps=$(gpu_apps); [ -z "$apps" ] && break; sleep 2; done
[ -z "$apps" ] || die "inference GPUs ${WW_GPUS:-1,2} still in use after stopping production: $apps"
t0=$(date +%s)
echo "boot_start $(date -Is)" >> "$OUT/session.meta"
compose up --no-build -d > "$OUT/compose-up.log" 2>&1 || die "compose up failed (see $OUT/compose-up.log)"
up=0
for _ in $(seq 1 400); do
    docker logs "$SERVICE" 2>&1 | grep -q "^serving" && { up=1; sleep 3; break; }
    running "$SERVICE" || die "server exited during boot"
    sleep 5
done
[ $up = 1 ] || die "server did not come up"
export BOOT_S=$(( $(date +%s) - t0 ))
echo "serving $(date -Is) boot_s=$BOOT_S" >> "$OUT/session.meta"
docker exec "$SERVICE" env | grep -E '^CUDA_|^WW_|^DS4_' | sort > "$OUT/session.env"  # ww-env: legacy (a leaked DS4_ name shows in the dump)
if [ "${WATCHDOG:-1}" = 1 ]; then
    mkdir -p "$OUT/wd"; ln -sfn "$P" "$OUT/wd/prefix-scratch"   # the watchdog reads <dir>/prefix-scratch for cores
    METRICS_URL="$BASE/metrics" env -u SHELLOPTS bash "$HERE/hang/hang_watchdog.sh" "$OUT/wd" session & WD=$!
fi
if [ $PRIME = none ]; then
    rc=0
else
    "${PYW[@]}" run --backend docker --plan "$OUT/plan.json" --out "$OUT" --prime "$PRIME" --prefix-dir "$P" --base "$BASE" \
        --hang-file "$OUT/wd/HANG-session" --tools-dir "$WT/tools"
    rc=$?
fi
if [ $rc = 0 ] && [ "${HOLD:-0}" = 1 ]; then
    [ "${HOLD_MEASURE:-1}" = 1 ] && measure_begin hold   # lib.sh: builds stay frozen for the whole hold
    echo "$(date -Is) holding the engine (touch $OUT/RELEASE to finish)" | tee -a "$OUT/runner.log" > "$OUT/HOLDING"
    held=0
    while [ ! -e "$OUT/RELEASE" ] && running "$SERVICE" && [ $held -lt "${HOLD_MAX_S:-21600}" ]; do sleep 10; held=$((held + 10)); done
    measure_end
    echo "$(date -Is) hold ended after ${held} s ($([ -e "$OUT/RELEASE" ] && echo released || { running "$SERVICE" && echo timeout || echo 'container gone'; }))" >> "$OUT/runner.log"
    rm -f "$OUT/HOLDING"
    [ -e "$OUT/RELEASE" ] || touch "$OUT/HOLD-EXPIRED"
fi
if [ $rc != 0 ] && running "$SERVICE"; then
    env -u SHELLOPTS bash "$HERE/hang/hang_stacks.sh" stacks "$SERVICE" "$OUT/fault" >> "$OUT/runner.log" 2>&1
fi
[ $PRIME = none ] || "${PYW[@]}" report --out "$OUT" --wt "$WT" --image "$WW_IMAGE"
exit $rc
