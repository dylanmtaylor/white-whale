#!/bin/bash
# prefix_grid.sh [--dry-run] [ENV=VAL...]
# The WW_PREFIX_GRID bracket (plans/prefix-grid-bracket.md), unattended. WW_PREFIX_GRID is boot-only, so every arm is a
# COLD boot of WW_IMAGE with a fresh, empty private prefix tier (lib.sh server_up empties $WW_BENCH_OUT/prefix-scratch).
#
#   Arms (ARMS="L1 G1 G2 L2"): L = WW_PREFIX_GRID=0 (legacy), G = WW_PREFIX_GRID=1. Each runs tools/app_build.py once,
#     first pass only (fresh tier = the real-session regime), C1, greedy, v2 defaults (40k history, 8,192 tokens, 4
#     requests per turn, 0.5 s tool delay), all five tasks (APP_TASKS=a,b to narrow), with --transcripts and the engine
#     log (`prefix tier=` and `prefix grid restore=` lines per request), /metrics before/after.
#   IDLE=1 (default): I1 = grid + WW_IDLE_TOOL_PREFILL_MAX_TOKENS=131072 (idle tool prefill fires on every tool call;
#     identity against the main arms).
#   SHORT=1 (default 0): the same-block arms S0 (grid, idle off: cap 0) and S1 (grid, cap 131072), both with
#     --tool-results short ("ok": the next prompt ends in the turn's own 64-token block); S1 must hash-match S0.
#   Cold identity (COLD_TURNS=3): prefix_grid.py select picks crossing requests from G1 (predicted grid restore beyond
#     the legacy one, confirmed `restore=grid` first, one per task first); each is re-sent verbatim from G1's transcript
#     as the FIRST request of its own fresh boot K<n> (empty tier: nothing to restore; `restored` must be 0), so its
#     output is the cold-prefill output. COLD_MODES=alternate (default: K1 grid, K2 legacy, K3 grid) | grid | legacy |
#     both (K<n>G and K<n>L per request).
#   Guard (GUARD=grid, default | both | none): warm_bracket.sh C with PRIME=cold PHASES=c1,25k on a grid boot (both: also
#     a legacy boot; then c1/25k tok/s must be within ±8 %): prime / C1 / 25k hashes against the r82 references.
# Gate (prefix_grid.py report): any per-request output hash difference across L1/G1/G2/L2 (and I1; S0/S1), or a cold
# re-send differing from the restored runs = reject. Xid change or fatal line = stop (the session stops at once).
# Promote: identity holds, crossing-request TTFT lower on both G samples than on both L samples, non-crossing TTFT
# within +8 %, guards ok. Report: <out>/report.md, <out>/summary.json.
#
# Environment: WW_IMAGE (required), WW_BENCH_OUT (default benchmarks/results/agents/prefix-grid-<timestamp>),
#   STOP_PRODUCTION=1 (required when production is up; production is restored at exit whenever it is down, lib.sh
#   restore_at_exit, unless NO_RESTORE=1; the last line is `production: up|DOWN`), WW_GPU_LOCK
#   (default /tmp/ds4-gpu-job.lock), WW_GPUS, WW_ENV_FILE, WW_PORT/WW_BASE as lib.sh. ENV=VAL arguments reach every boot
#   (and the guard's BOOT_ENV). Run with `env -u SHELLOPTS bash` (the login SHELLOPTS onecmd trap). Never uses pkill.
# Time: ~105 min by default (4 x (90 s boot + ~15 min app) + I1 + 3 cold boots x ~3 min + guard ~11 min); --dry-run
# prints the plan and the estimate.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
# shellcheck source=../../tools/ww_env.sh
source "$ROOT/tools/ww_env.sh"; ww_env_import
die() { echo "prefix_grid: $*" >&2; exit 2; }
MODE=real
case ${1:-} in --dry-run) MODE=dry; shift ;; -h|--help) sed -n '2,36p' "$0"; exit 0 ;; esac
EXTRA=()
for a in "$@"; do
    case $a in *=*) EXTRA+=("$(ww_env_kv "$a")") ;; *) die "unknown argument $a (ENV=VAL only)" ;; esac
done
ARMS=${ARMS:-L1 G1 G2 L2}
IDLE=${IDLE:-1}; SHORT=${SHORT:-0}; COLD_TURNS=${COLD_TURNS:-3}; COLD_MODES=${COLD_MODES:-alternate}
GUARD=${GUARD:-grid}; APP_TASKS=${APP_TASKS:-}
case $COLD_MODES in alternate|grid|legacy|both) ;; *) die "COLD_MODES must be alternate, grid, legacy or both" ;; esac
case $GUARD in grid|both|none) ;; *) die "GUARD must be grid, both or none" ;; esac
[ "$IDLE" = 1 ] && ARMS="$ARMS I1"
[ "$SHORT" = 1 ] && ARMS="$ARMS S0 S1"
CAP=131072
PY=(python3 -I "$HERE/prefix_grid.py")

# arm_env NAME: the boot settings of an arm (on top of production.env and the ENV=VAL arguments)
arm_env() {
    case $1 in
    L*) echo "WW_PREFIX_GRID=0" ;;
    G*) echo "WW_PREFIX_GRID=1" ;;
    I*|S1) echo "WW_PREFIX_GRID=1 WW_IDLE_TOOL_PREFILL_MAX_TOKENS=$CAP" ;;
    S0) echo "WW_PREFIX_GRID=1 WW_IDLE_TOOL_PREFILL_MAX_TOKENS=0" ;;
    *) return 1 ;;
    esac
}
# arm_args NAME: extra app_build.py arguments
arm_args() {
    case $1 in
    I*) echo "--idle-cap $CAP" ;;
    S0) echo "--tool-results short --idle-cap 0" ;;
    S1) echo "--tool-results short --idle-cap $CAP" ;;
    esac
}
# cold_modes I: the boot mode(s) of cold request I (1-based)
cold_modes() {
    case $COLD_MODES in
    alternate) [ $(( $1 % 2 )) = 1 ] && echo grid || echo legacy ;;
    both) echo "grid legacy" ;;
    *) echo "$COLD_MODES" ;;
    esac
}
# cold_name I MODE: the boot directory of cold request I (K<i>; K<i>G / K<i>L with COLD_MODES=both)
cold_name() {
    if [ "$COLD_MODES" = both ]; then echo "K$1$([ "$2" = grid ] && echo G || echo L)"; else echo "K$1"; fi
}
app_cmd() { # app_cmd NAME DIR
    echo "python3 -I $ROOT/tools/app_build.py --base \$BASE${APP_TASKS:+ --tasks $APP_TASKS} --transcripts $2/transcripts" \
         "--log-cmd 'docker logs -t --since {since} white-whale-bench' $(arm_args "$1")"
}

ts=$(date +%Y%m%d-%H%M%S)
OUT=${WW_BENCH_OUT:-$ROOT/benchmarks/results/agents/prefix-grid-$ts}
if [ $MODE = dry ]; then
    n_arms=$(wc -w <<< "$ARMS")
    n_cold=$COLD_TURNS; [ "$COLD_MODES" = both ] && n_cold=$(( 2 * COLD_TURNS ))
    n_guard=0; [ "$GUARD" = grid ] && n_guard=1; [ "$GUARD" = both ] && n_guard=2
    echo "prefix-grid bracket: image ${WW_IMAGE:-<WW_IMAGE>}, out $OUT"
    echo "extra boot env: ${EXTRA[*]:-(none)}"
    for a in $ARMS; do
        echo "  $a: cold boot, fresh tier, $(arm_env "$a")"
        echo "      $(app_cmd "$a" "$OUT/$a")"
    done
    echo "  select: ${PY[*]} select --out $OUT --n $COLD_TURNS"
    for i in $(seq 1 "$COLD_TURNS"); do
        for m in $(cold_modes "$i"); do
            echo "  $(cold_name "$i" "$m") ($m): cold boot, fresh tier, WW_PREFIX_GRID=$([ "$m" = grid ] && echo 1 || echo 0);" \
                 "${PY[*]} cold --out $OUT --index $((i - 1)) --arm $(cold_name "$i" "$m") --mode $m"
        done
    done
    for g in $([ "$GUARD" = both ] && echo "G L" || { [ "$GUARD" = grid ] && echo G; }); do
        echo "  guard-$g: PRIME=cold PHASES=c1,25k BOOT_ENV=\"WW_PREFIX_GRID=$([ "$g" = G ] && echo 1 || echo 0)" \
             "${EXTRA[*]}\" warm_bracket.sh C"
    done
    echo "  report: ${PY[*]} report --out $OUT"
    # minutes: boot 1.5, app first pass ~15 (5 tasks), cold boot ~3, guard (boot + cold prime + c1 + 25k) ~11
    echo "estimate: ~$(( n_arms * 33 / 2 + n_cold * 3 + n_guard * 11 )) min ($n_arms arm boots, $n_cold cold boots," \
         "$n_guard guard boots)"
    exit 0
fi

# ---------------------------------------------------------------------------------------------- real
[ -n "${WW_IMAGE:-}" ] || die "set WW_IMAGE to the engine image under test"
command -v docker >/dev/null || die "docker not found"
command -v nvidia-smi >/dev/null || die "nvidia-smi not found (needed for the GPU-in-use check)"
docker image inspect "$WW_IMAGE" >/dev/null 2>&1 || die "image $WW_IMAGE not found (build it first)"
mkdir -p "$OUT" && OUT=$(cd "$OUT" && pwd) || die "cannot create $OUT"
exec 9>"${WW_GPU_LOCK:-/tmp/ds4-gpu-job.lock}"
flock -n 9 || die "another GPU job holds ${WW_GPU_LOCK:-/tmp/ds4-gpu-job.lock}: one GPU job at a time"
export WW_BENCH_OUT=$OUT
# shellcheck source=lib.sh
source "$HERE/lib.sh"
require_ww_image "$WW_IMAGE" || exit 2
docker ps -q -f "name=^$SERVICE\$" | grep -q . && die "a harness engine ($SERVICE) is already running"
prod_up=0; production_running && prod_up=1
[ $prod_up = 1 ] && [ "${STOP_PRODUCTION:-0}" != 1 ] && \
    die "production is up. Rerun with STOP_PRODUCTION=1 to stop it for this session; the exit trap restores it"
if [ $prod_up = 0 ]; then
    apps=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader -i "${WW_GPUS:-1,2}" 2>/dev/null)
    [ -z "$apps" ] || die "inference GPUs ${WW_GPUS:-1,2} are in use by: $apps"
fi
load_key || exit 1
XB=$(xid_count)
{ echo "start=$(date -Is)"; echo "image=$WW_IMAGE"
  echo "image_id=$(docker image inspect "$WW_IMAGE" --format '{{.Id}}')"
  echo "revision=$(docker image inspect "$WW_IMAGE" --format '{{index .Config.Labels "org.opencontainers.image.revision"}}')"
  echo "arms=$ARMS"; echo "cold_turns=$COLD_TURNS"; echo "cold_modes=$COLD_MODES"; echo "guard=$GUARD"
  echo "extra=${EXTRA[*]}"; echo "prod_up=$prod_up"; echo "xid_before=$XB"; } > "$OUT/session.meta"
note() { echo "$(date -Is) $*" | tee -a "$OUT/runner.log"; }

on_exit() {
    local rc=$?
    trap - EXIT; trap '' INT TERM HUP
    docker ps -aq -f "name=^$SERVICE\$" | grep -q . && server_down
    { echo "xid_after=$(xid_count)"; echo "end=$(date -Is)"; echo "rc=$rc"; } >> "$OUT/session.meta"
    "${PY[@]}" report --out "$OUT" 2>&1 | tee -a "$OUT/runner.log"
    # lib.sh restore_at_exit: the end-of-run rule (decision in restore.log); RESTORE=always restores on any host
    local force=""; [ "${RESTORE:-}" = always ] && [ "${NO_RESTORE:-0}" != 1 ] && force="RESTORE=always"
    restore_at_exit "$force" || note "RESTORE FAILED: production is not running (restore it by hand)"
    auth_cleanup
    production_postcheck
    echo "$rc" > "$OUT/DONE"
    exit "$rc"
}
trap on_exit EXIT; HARNESS_RESTORE_ARMED=1   # lib.sh server_up: this handler applies the restore rule
auth_header_file || exit 1  # tools/ww_env.sh (via lib.sh): the key for ww_curl, never on a command line
trap 'exit 130' INT TERM HUP

# boot NAME ENV...: cold boot with a fresh tier; writes NAME/meta, NAME/env; checks the grid boot line
boot() {
    local name=$1 d="$OUT/$1"; shift
    mkdir -p "$d"
    local xb t0; xb=$(xid_count); t0=$(date +%s)
    { echo "env=$*"; echo "xid_before=$xb"; echo "boot_start=$(date -Is)"; } > "$d/meta"
    note "$name: boot ($*)"
    if ! server_up "$@" "${EXTRA[@]}"; then
        echo "boot=failed" >> "$d/meta"; return 1   # finish saves the log and stops the container
    fi
    echo "boot_s=$(( $(date +%s) - t0 ))" >> "$d/meta"
    docker exec "$SERVICE" env | grep -E '^CUDA_|^WW_' | sort > "$d/env"
    local line; line=$(docker logs "$SERVICE" 2>&1 | grep -m1 '^prefix grid: ' || true)
    echo "grid_line=$line" >> "$d/meta"
    case " $* " in
    *" WW_PREFIX_GRID=1 "*) [[ $line == "prefix grid: on"* ]] || { echo "rc=grid-not-on" >> "$d/meta"; return 3; } ;;
    *) [[ $line == "prefix grid: on"* ]] && { echo "rc=grid-on-in-legacy" >> "$d/meta"; return 3; } ;;
    esac
    return 0
}
# finish NAME RC: save the log, stop the engine, record Xid and fatal lines; non-zero when the session must stop
finish() {
    local name=$1 rc=$2 d="$OUT/$1"
    docker logs -t "$SERVICE" > "$d/server.log" 2>&1
    server_down
    local xa fatal; xa=$(xid_count); fatal=$("${PY[@]}" scan "$d/server.log")
    gzip -f "$d/server.log"
    { echo "xid_after=$xa"; echo "fatal=$fatal"; echo "rc=$rc"; echo "end=$(date -Is)"; } >> "$d/meta"
    local xb; xb=$(sed -n 's/^xid_before=//p' "$d/meta" | head -1)
    if [ "$xa" != "$xb" ] || [ "$fatal" != 0 ]; then
        note "$name: STOP (Xid $xb -> $xa, $fatal fatal line(s))"; touch "$OUT/FAULT"; return 1
    fi
    return 0
}
metrics() { ww_curl -s -m 10 "$BASE/metrics"; }

run_arm() {
    local name=$1 d="$OUT/$1" rc=0
    # shellcheck disable=SC2046  # arm_env is a word list
    boot "$name" $(arm_env "$name") || rc=$?
    if [ $rc = 0 ]; then
        metrics > "$d/metrics-before.json"
        local t0; t0=$(date +%s)
        note "$name: app_build first pass"
        measure_begin "$name:app"   # lib.sh: timed window (tools/ww_build.sh freezes builds)
        # shellcheck disable=SC2046
        python3 -I "$ROOT/tools/app_build.py" --base "$BASE" ${APP_TASKS:+--tasks "$APP_TASKS"} \
            --transcripts "$d/transcripts" --log-cmd "docker logs -t --since {since} $SERVICE" $(arm_args "$name") \
            > "$d/app.jsonl" 2> "$d/app.err" || rc=$?
        measure_end
        echo "app_s=$(( $(date +%s) - t0 ))" >> "$d/meta"
        metrics > "$d/metrics-after.json"
        note "$name: app rc=$rc, $(tail -1 "$d/app.err" 2>/dev/null)"
    fi
    finish "$name" "$rc" || return 1
    [ $rc = 3 ] && { note "$name: precondition failed ($(grep -m1 '^grid_line=' "$d/meta"))"; return 1; }
    return 0
}

run_cold() { # run_cold I MODE
    local i=$1 mode=$2 rc=0 name; name=$(cold_name "$1" "$2")
    local g=0; [ "$mode" = grid ] && g=1
    boot "$name" "WW_PREFIX_GRID=$g" || rc=$?
    [ $rc = 0 ] && { "${PY[@]}" cold --out "$OUT" --index $((i - 1)) --arm "$name" --mode "$mode" --base "$BASE" \
        2>> "$OUT/$name/cold.err" | tee -a "$OUT/runner.log" || rc=$?; }
    finish "$name" "$rc"
}

run_guard() { # run_guard G|L
    local g=$1 v=0; [ "$g" = G ] && v=1
    local d="$OUT/guard-$g"; mkdir -p "$d"
    note "guard-$g: warm_bracket.sh C (PRIME=cold PHASES=c1,25k WW_PREFIX_GRID=$v)"
    local xb; xb=$(xid_count)
    WW_BENCH_OUT="$d" PRIME=cold PHASES=c1,25k BOOT_ENV="WW_PREFIX_GRID=$v${EXTRA[*]:+ ${EXTRA[*]}}" \
        WW_GPU_LOCK="$OUT/guard.lock" NO_RESTORE=1 STOP_PRODUCTION=0 \
        env -u SHELLOPTS bash "$HERE/warm_bracket.sh" C > "$d/guard.out" 2>&1
    local rc=$? xa; xa=$(xid_count)
    { echo "rc=$rc"; echo "xid_before=$xb"; echo "xid_after=$xa"; } > "$d/guard.meta"
    note "guard-$g: rc=$rc"
    [ "$xa" = "$xb" ] || { note "guard-$g: STOP (Xid $xb -> $xa)"; touch "$OUT/FAULT"; return 1; }
}

# ---------------------------------------------------------------------------------------- session
stop_production
for a in $ARMS; do
    run_arm "$a" || exit 1
done
"${PY[@]}" select --out "$OUT" --n "$COLD_TURNS" | tee -a "$OUT/runner.log"
n=$(python3 -c 'import json,sys; print(len(json.load(open(sys.argv[1])).get("requests", [])))' "$OUT/select.json" 2>/dev/null || echo 0)
for i in $(seq 1 "$n"); do
    for m in $(cold_modes "$i"); do run_cold "$i" "$m" || exit 1; done
done
case $GUARD in
grid) run_guard G || exit 1 ;;
both) { run_guard G && run_guard L; } || exit 1 ;;
esac
exit 0
