#!/bin/bash
# turn_ttft.sh [--dry-run] STEP=<step> [ARM=<arm>] [NAME=VAL...] [WW_X=VAL...]
# The turn-TTFT bracket (plans/turn-ttft-bracket.md), one step per invocation: every invocation finishes in < 10 min,
# is started with nohup and polled by one background waiter. The session directory WW_BENCH_OUT is required (it
# carries the session across invocations). A boot is a warm_bracket.sh HOLD=1 PRIME=none session: a cold boot of
# WW_IMAGE with a fresh, empty private prefix tier (<out>/<boot>/hold/prefix-scratch), no prime, held in the
# background (GPU lock, watchdog) until the next boot / release / end; the steps run their clients against it.
#
# Steps (ARM = the boot's arm; the held boot must be of that arm):
#   boot ARM=<arm> [BOOT=<dir>]   release any held boot, then boot and hold ARM (dir BOOT, default ARM); records
#                                 /metrics, free -b, the arm env. Arms: L (WW_PREFIX_TURN_STEPS=0), B (=1, gap 1024),
#                                 B5 (gap 512), I (as B), K / KL (as B / L), Lg (as L); round 2 phase 2
#                                 (plans/turn-ttft-round2.md): W / KW (= B: production's schedule, own-output off as pinned), E / KE (+
#                                 WW_IDLE_OWN_OUTPUT=1), Es (+ =solo), O (+ WW_PREFIX_OWN_OUTPUT_KV=1). Boot env = production.env +
#                                 identity pins + TIMERS (WW_STEP_TIMING=1 WW_TIMING_RESTORES=1 WW_PREFILL_TIMING=1)
#                                 + the arm + WW_X=VAL arguments
#   g1 g2 t1a t1b t2a t2b         planning halves H1 / H2: greedy, T 1 seed 20261210, T 1 seed 1000
#   c3a c3b                       H1 / H2 --clients 3, greedy
#   c3t1a c3t1b c3t2a c3t2b       H1 / H2 --clients 3, T 1 seed 20261210 / seed 1000 (plans/c3-runtime-bracket.md)
#   solo1a solo1b solo2a solo2b   H1 / H2 --solo-client 1 / 2, greedy
#   ud1 ud2 udt1a udt1b udt2a udt2b  closed loop (round 2 phase 3): as g1 g2 t1a t1b t2a t2b with a user think time
#                                 (USER_DELAY, default 2 s) before every user turn after a session's first and the
#                                 client's re-send mode (RESEND=exact|drop-reasoning|space-reasoning, default exact)
#   udc6                          closed loop, planning set --clients 6 --history 100000 (HISTORY=) --max-tokens 4096
#                                 (MAX_TOKENS=; session N's G-b3): gate G-b3 (TASKS=plan-configurator-state fits 10 min)
#   udsa udsb                     closed loop, H1 / H2 at T 1 with SEED= (fresh prompts on a used boot)
#   udm1 udm1s                    closed loop, H1 --clients 2 at T 1 (SEED=), client 0 exact and client 1
#                                 drop-reasoning (RESEND=exact,drop-reasoning; review r3 M4: the mismatching client's
#                                 waits and TTFT); udm1s: client 1 alone (--solo-client 1)
#   idle1 idle2                   H1 / H2 --history 8000 --tool-delay 0.5, greedy
#   def1a def1b def2a def2b       default set split 3 + 2 tasks, C1 then --clients 2, greedy
#   select [KIND=own-exact]       prefix_grid.py select --kind turn on <out>/B g1,g2 -> <out>/select-turn.json; with
#                                 KIND=own-exact: turn_ttft.py select --kind own-exact on <out>/E (SRC=) g1,g2 ->
#                                 <out>/select-own-exact.json (requests restored at an end clip); `cold KIND=own-exact`
#                                 then takes its picks from that file
#   pair HALF=a|b                 chain re-send of <out>/B's t1<HALF> (turn_ttft.py chain: recorded prompts in order,
#                                 open loop, recorded seeds and tool delays) on the held boot (a fresh L-pair or B-pair);
#                                 TSET=t2: the seed-1000 run t2<HALF> instead (files pair2-<HALF>); MIN_GAP=S: every
#                                 request but the first waits at least S s (files pair-<HALF>-gap<S>)
#   cold ARM=K|KL PICK=<i>        own boot K<i> / KL<i>: re-send pick i of select-turn.json verbatim as the first
#                                 request (restored must be 0), then release. Or KEY=<task/turn.req> SRC=<boot>
#                                 SRC_STEP=<step> LABEL=<l> (e.g. the idle-restored request on a fresh I boot)
#   seed ARM=B|K [PICK=1]         own boot B-seed / K-seed: the pick at T 1 with SEED (default 20261210); on B the
#                                 previous request is sent first (max_tokens 1) so the pick restores at its clip
#   guard ARM=B|L PHASE=prime|c1|c6|25k
#                                 release, then warm_bracket.sh C (prime: PRIME=cold PHASES=needle; others PRIME=warm
#                                 PHASES=<phase>) with the arm env (no prefill timers unless GUARD_TIMERS=1)
#   release                       release the held boot (log saved, Xid / fatal checked)
#   end                           release, restore production, smoke (pong), delete the private tiers, report
#   report                        turn_ttft_report.py <out>
# Options: SET="WW_X=v,WW_Y=w" flips runtime-switchable flags (warm_bracket.py flip, idle engine) before a client
#   step on the held boot (e.g. B5 as SET=WW_PREFIX_TURN_MIN_GAP=512 on a fresh B boot; snapshots carry the gap in
#   their key, so values never restore each other's); TASKS=<ids> overrides a step's task list; STEP_TIMEOUT (900 s);
#   RUN=<label> names a client step's files (<boot>/<label>.jsonl, .meta, metrics, transcripts; default the step
#   name), so one step can run several times on a held boot (the arms of a runtime bracket).
# Faults: an Xid change or a fatal engine line after any step writes <out>/FAULT, releases the boot, restores
#   production and exits 1; later invocations refuse to run until FAULT is removed.
# Environment: WW_IMAGE (required), WW_BENCH_OUT (required), STOP_PRODUCTION=1 (when production is up), WW_GPU_LOCK,
#   WW_GPUS, WW_ENV_FILE, WW_PORT / WW_BASE as lib.sh. The end smoke asks the restored engine ($BASE, model WW_MODEL_ID);
#   LITELLM_BASE (e.g. http://127.0.0.1:4000) + LITELLM_MODEL send it through a proxy instead. Run with
#   `env -u SHELLOPTS bash`. Never uses pkill.
# Production at the end of a step (since 2026-12-13, ops review pass 2 N2; last output line `production: up|DOWN`):
#   - a held boot runs (boot, client steps, pair): production stays down; the hold restores it when it expires
#     (HOLD_MAX_S, default 3600; RESTORE_IF_EXPIRED=1), or STEP=release / STEP=end;
#   - CHAIN=1 on a successful step without a held boot (guard, cold, seed, release, select): an explicit opt-out like
#     NO_RESTORE=1. Production stays down until the next step without CHAIN=1 or a manual tools/ww up; the last line
#     is `production: DOWN (CHAIN=1)` (ops review pass 3, R3 / R4: no detached restorer);
#   - a step refused by its checks (exit 2: a bad argument, no WW_BENCH_OUT, FAULT, no WW_IMAGE, image missing, no key,
#     no held boot, ...) or STEP=report changes nothing: it neither stops nor starts production (another session may
#     hold it down). After a CHAIN=1 step (<out>/CHAIN-DOWN) the last line is
#     `production: DOWN (CHAIN=1 from the previous step)`;
#   - every other step (end, a failing step, a step without CHAIN=1): the restore rule (lib.sh restore_at_exit) now.
#     STEP=end needs no WW_IMAGE (it boots nothing) and applies the rule even when refused.
# A refused step exits before it stops anything. Every real-mode exit, refusals included, ends with the `production:`
# line: the EXIT trap goes in before the first check (ops review pass 4, S3).
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
# shellcheck source=../../tools/ww_env.sh
source "$ROOT/tools/ww_env.sh"; ww_env_import
die() { echo "turn_ttft: $*" >&2; exit 2; }   # exit 2 = refused (on_exit)
# refuse MSG: an argument error found before the EXIT trap exists; the first one is reported (die) once the trap is in
REFUSE=""
refuse() { [ -n "$REFUSE" ] || REFUSE=$*; }
MODE=real
case ${1:-} in --dry-run) MODE=dry; shift ;; -h|--help) sed -n '2,75p' "$0"; exit 0 ;; esac
EXTRA=()
STEP="" ARM="" BOOT="" HALF="" PICK="" PHASE="" KEY="" SRC="" SRC_STEP="" LABEL="" SET="${SET:-}" TASKS="${TASKS:-}"
KIND="${KIND:-turn}" TSET="${TSET:-t1}" MIN_GAP="${MIN_GAP:-}" RESEND="${RESEND:-}" USER_DELAY="${USER_DELAY:-}"
RUN="${RUN:-}" CHAIN=""   # CHAIN: an argument only (never inherited), see the header
for a in "$@"; do
    case $a in
    STEP=*|ARM=*|BOOT=*|HALF=*|PICK=*|PHASE=*|KEY=*|SRC=*|SRC_STEP=*|LABEL=*|SET=*|TASKS=*|SEED=*|RUN=*|KIND=*|TSET=*|MIN_GAP=*|RESEND=*|USER_DELAY=*|HISTORY=*|MAX_TOKENS=*|CHAIN=*)
        declare "$a" ;;
    *=*) EXTRA+=("$(ww_env_kv "$a")") ;;
    *) refuse "unknown argument $a (NAME=VAL only)" ;;
    esac
done
[ -n "$STEP" ] || refuse "STEP=<step> required (see --help)"
case $CHAIN in ""|0|1) ;; *) refuse "CHAIN=0|1" ;; esac
SEED=${SEED:-20261210}
STEP_TIMEOUT=${STEP_TIMEOUT:-900}
TIMERS="WW_STEP_TIMING=1 WW_TIMING_RESTORES=1 WW_PREFILL_TIMING=1"
H1=plan-configurator-state,plan-fastapi-review
H2=plan-rust-async,plan-dashboard-spec
PY=(python3 -I "$HERE/turn_ttft.py")
PYG=(python3 -I "$HERE/prefix_grid.py")
APP=(python3 -I "$ROOT/tools/app_build.py")
SERVICE=white-whale-bench

arm_env() { # arm_env ARM: the boot settings of an arm (on top of production.env and the identity pins)
    case $1 in
    L|KL|Lg) echo "WW_PREFIX_TURN_STEPS=0" ;;
    B|K|I) echo "WW_PREFIX_TURN_STEPS=1 WW_PREFIX_TURN_MIN_GAP=1024" ;;
    B5) echo "WW_PREFIX_TURN_STEPS=1 WW_PREFIX_TURN_MIN_GAP=512" ;;
    W|KW) echo "WW_PREFIX_TURN_STEPS=1 WW_PREFIX_TURN_MIN_GAP=1024" ;;
    E|KE) echo "WW_PREFIX_TURN_STEPS=1 WW_PREFIX_TURN_MIN_GAP=1024 WW_IDLE_OWN_OUTPUT=1" ;;
    Es) echo "WW_PREFIX_TURN_STEPS=1 WW_PREFIX_TURN_MIN_GAP=1024 WW_IDLE_OWN_OUTPUT=solo" ;;
    O) echo "WW_PREFIX_TURN_STEPS=1 WW_PREFIX_TURN_MIN_GAP=1024 WW_PREFIX_OWN_OUTPUT_KV=1" ;;
    *) return 1 ;;
    esac
}
# step_args STEP: app_build.py arguments of a client step (empty: not a client step)
step_args() {
    local t1 t2 h="--history ${HISTORY:-40000}"
    case $1 in
    g1) echo "--tasks ${TASKS:-$H1} $h" ;;
    g2) echo "--tasks ${TASKS:-$H2} $h" ;;
    t1a) echo "--tasks ${TASKS:-$H1} --temperature 1 --seed-base 20261210 $h" ;;
    t1b) echo "--tasks ${TASKS:-$H2} --temperature 1 --seed-base 20261210 $h" ;;
    t2a) echo "--tasks ${TASKS:-$H1} --temperature 1 --seed-base 1000 $h" ;;
    t2b) echo "--tasks ${TASKS:-$H2} --temperature 1 --seed-base 1000 $h" ;;
    c3a) echo "--tasks ${TASKS:-$H1} --clients 3 $h" ;;
    c3b) echo "--tasks ${TASKS:-$H2} --clients 3 $h" ;;
    c3t1a) echo "--tasks ${TASKS:-$H1} --clients 3 --temperature 1 --seed-base 20261210 $h" ;;
    c3t1b) echo "--tasks ${TASKS:-$H2} --clients 3 --temperature 1 --seed-base 20261210 $h" ;;
    c3t2a) echo "--tasks ${TASKS:-$H1} --clients 3 --temperature 1 --seed-base 1000 $h" ;;
    c3t2b) echo "--tasks ${TASKS:-$H2} --clients 3 --temperature 1 --seed-base 1000 $h" ;;
    solo1a) echo "--tasks ${TASKS:-$H1} --solo-client 1 $h" ;;
    solo1b) echo "--tasks ${TASKS:-$H2} --solo-client 1 $h" ;;
    # closed loop (round 2 phase 3): a user think time before every user turn after a session's first, the client's
    # re-send mode (turn_ttft.py closed-loop; RESEND=drop-reasoning is the Codex-like mismatching client)
    ud1|ud2|udt1a|udt1b|udt2a|udt2b|udc6|udm1|udm1s|udsa|udsb)
        local u="--user-delay ${USER_DELAY:-2} --resend ${RESEND:-exact}"
        case $1 in
        ud1) echo "--tasks ${TASKS:-$H1} $u $h" ;; ud2) echo "--tasks ${TASKS:-$H2} $u $h" ;;
        udt1a) echo "--tasks ${TASKS:-$H1} --temperature 1 --seed-base 20261210 $u $h" ;;
        udt1b) echo "--tasks ${TASKS:-$H2} --temperature 1 --seed-base 20261210 $u $h" ;;
        udt2a) echo "--tasks ${TASKS:-$H1} --temperature 1 --seed-base 1000 $u $h" ;;
        udt2b) echo "--tasks ${TASKS:-$H2} --temperature 1 --seed-base 1000 $u $h" ;;
        udc6) echo "--tasks ${TASKS:-planning} --clients 6 --history ${HISTORY:-100000} --max-tokens ${MAX_TOKENS:-4096} $u" ;;
        # T 1 with SEED (any base; default 20261210): fresh prompts on a boot that already ran the other steps (a
        # greedy re-run of g1 / ud1 would restore every prompt), e.g. USER_DELAY=0 SEED=777 for the fixture's own gap
        udsa) echo "--tasks ${TASKS:-$H1} --temperature 1 --seed-base $SEED $u $h" ;;
        udsb) echo "--tasks ${TASKS:-$H2} --temperature 1 --seed-base $SEED $u $h" ;;
        # review r3 M4: two concurrent clients at T 1 (SEED), client 0 exact, client 1 drop-reasoning (Codex-like);
        # udm1s: client 1's workload alone (--solo-client 1, its own mode), run with another SEED
        udm1) echo "--tasks ${TASKS:-$H1} --clients 2 --temperature 1 --seed-base $SEED --user-delay ${USER_DELAY:-2} --resend ${RESEND:-exact,drop-reasoning} $h" ;;
        udm1s) echo "--tasks ${TASKS:-$H1} --solo-client 1 --temperature 1 --seed-base $SEED --user-delay ${USER_DELAY:-2} --resend ${RESEND:-exact,drop-reasoning} $h" ;;
        esac ;;
    solo2a) echo "--tasks ${TASKS:-$H1} --solo-client 2 $h" ;;
    solo2b) echo "--tasks ${TASKS:-$H2} --solo-client 2 $h" ;;
    idle1) echo "--tasks ${TASKS:-$H1} --history 8000 --tool-delay 0.5" ;;
    idle2) echo "--tasks ${TASKS:-$H2} --history 8000 --tool-delay 0.5" ;;
    def1a|def1b|def2a|def2b)
        t1=$(python3 -I -c 'import sys; sys.path.insert(0, sys.argv[1]); import app_build as a; print(",".join(a.TASK_IDS[:3]))' "$ROOT/tools")
        t2=$(python3 -I -c 'import sys; sys.path.insert(0, sys.argv[1]); import app_build as a; print(",".join(a.TASK_IDS[3:]))' "$ROOT/tools")
        case $1 in
        def1a) echo "--tasks ${TASKS:-$t1} $h" ;; def1b) echo "--tasks ${TASKS:-$t2} $h" ;;
        def2a) echo "--tasks ${TASKS:-$t1} --clients 2 $h" ;; def2b) echo "--tasks ${TASKS:-$t2} --clients 2 $h" ;;
        esac ;;
    esac
}
client_cmd() { # client_cmd STEP DIR: the full app_build command line of a client step
    # shellcheck disable=SC2046
    echo "${APP[*]} --base \$BASE $(step_args "$1") --transcripts $2/transcripts-${RUN:-$1}" \
         "--log-cmd 'docker logs -t --since {since} $SERVICE'"
}
is_client() { [ -n "$(step_args "$1")" ]; }
pair_label() { # the file label of a pair step: pair-a, pair2-b, pair-a-gap2
    echo "pair$([ "$TSET" = t2 ] && echo 2)-$HALF${MIN_GAP:+-gap$MIN_GAP}"
}

OUT=${WW_BENCH_OUT:-}
case $STEP in
boot) [ -n "$ARM" ] || refuse "boot needs ARM="; arm_env "$ARM" >/dev/null || refuse "unknown arm $ARM" ;;
cold) [ -n "$ARM" ] || refuse "cold needs ARM=K|KL (or I with KEY=)"; [ -n "$PICK$KEY" ] || refuse "cold needs PICK= or KEY=" ;;
seed) case $ARM in B|K) ;; *) refuse "seed needs ARM=B|K" ;; esac ;;
guard) case $ARM in B|L|B5|Lg|W|E|Es|O) ;; *) refuse "guard needs ARM=B|L|W|E|Es|O" ;; esac
       case $PHASE in prime|c1|c6|25k) ;; *) refuse "guard needs PHASE=prime|c1|c6|25k" ;; esac ;;
pair) case $HALF in a|b) ;; *) refuse "pair needs HALF=a|b" ;; esac
      case $TSET in t1|t2) ;; *) refuse "pair needs TSET=t1|t2" ;; esac ;;
select) case $KIND in turn|own-exact) ;; *) refuse "select needs KIND=turn|own-exact" ;; esac ;;
release|end|report) ;;
*) is_client "$STEP" || refuse "unknown step $STEP" ;;
esac

# ---------------------------------------------------------------------------------------------- dry run
if [ $MODE = dry ]; then
    [ -z "$REFUSE" ] || die "$REFUSE"
    O=${OUT:-<WW_BENCH_OUT>}
    echo "turn-ttft step $STEP: image ${WW_IMAGE:-<WW_IMAGE>}, out $O, extra boot env: ${EXTRA[*]:-(none)}"
    case $STEP in
    boot) echo "  release the held boot; BOOT_ENV=\"$TIMERS $(arm_env "$ARM") ${EXTRA[*]}\" PRIME=none HOLD=1" \
               "NO_RESTORE=1 RESTORE_IF_EXPIRED=1 WW_BENCH_OUT=$O/${BOOT:-$ARM}/hold warm_bracket.sh (background);" \
               "wait for HOLDING; /metrics + free -b" ;;
    select) if [ "$KIND" = own-exact ]; then
                echo "  ${PY[*]} select --kind own-exact --src $O/${SRC:-E} --steps ${SRC_STEP:-g1,g2} --out $O/select-own-exact.json"
            else
                echo "  ${PYG[*]} select --kind turn --out $O --src $O/B --steps g1,g2"
            fi ;;
    pair) echo "  ${PY[*]} chain --src $O/${SRC:-B} --step $TSET$HALF${MIN_GAP:+ --min-gap $MIN_GAP} --base \$BASE" \
               "--log-cmd '...' > $O/<held>/$(pair_label).jsonl" ;;
    cold) echo "  boot ${ARM}${PICK} (fresh tier, $(arm_env "${ARM}" 2>/dev/null || arm_env B)); ${PY[*]} resend --src" \
               "$O/${SRC:-B} --step <pick step> --key <pick key> --expect-cold --out $O/${ARM}${PICK}/resend-cold.json; release" ;;
    seed) echo "  boot $ARM-seed; ${PY[*]} resend ... --temperature 1 --seed $SEED$([ "$ARM" = B ] && echo ' --prime-prev'); release" ;;
    guard) echo "  release; PRIME=$([ "$PHASE" = prime ] && echo cold || echo warm) PHASES=$([ "$PHASE" = prime ] && echo needle || echo "$PHASE")" \
                "BOOT_ENV=\"$(arm_env "$ARM") ${EXTRA[*]}\" NO_RESTORE=1 warm_bracket.sh C -> $O/guard-$ARM-$PHASE" ;;
    release) echo "  touch <held>/hold/RELEASE; wait for DONE; Xid / fatal check" ;;
    end) echo "  release; restore_production; smoke; rm -rf $O/*/hold/prefix-scratch $O/guard-*/prefix-scratch; turn_ttft_report.py $O" ;;
    report) echo "  python3 -I $HERE/turn_ttft_report.py $O" ;;
    *) echo "  ${SET:+warm_bracket.py flip S:$SET; }$(client_cmd "$STEP" "$O/<held boot>") > $O/<held boot>/${RUN:-$STEP}.jsonl" ;;
    esac
    case $STEP in
    report) ;;
    end) echo "  at exit: production restored (restore rule)" ;;
    *) if [ "$CHAIN" = 1 ]; then
           echo "  at exit: a held boot keeps production down; else CHAIN=1: production stays down (next step or tools/ww up)"
       else
           echo "  at exit: a held boot keeps production down; else production restored (restore rule; CHAIN=1 holds it down)"
       fi ;;
    esac
    exit 0
fi

# ---------------------------------------------------------------------------------------------- real
# The EXIT trap goes in before the first check that can refuse the step, so every exit prints the `production:` line
# (ops review pass 4, S3). A refused step changes nothing: it never stops or starts production (another session may
# hold it down), except STEP=end, whose purpose is the restore.
OUT=${WW_BENCH_OUT:-}
if [ -z "$OUT" ]; then
    refuse "set WW_BENCH_OUT to the session directory (shared by every step)"
elif ! mkdir -p "$OUT" 2>/dev/null; then
    refuse "cannot create $OUT"; OUT=""
fi
if [ -z "$OUT" ] && [ "$STEP" != end ]; then
    # no session directory: nothing to record and nothing to restore; production's state, then the refusal
    echo "turn_ttft: $REFUSE" >&2
    _pc=$(sed -n 's/^ *container_name: *\([^ #]*\).*/\1/p' "$ROOT/compose.yml" | head -1)
    _pc=${WW_PROD_CONTAINER:-${_pc:-white-whale}}
    docker ps -q -f "name=^$_pc\$" 2>/dev/null | grep -q . && { echo "production: up"; exit 2; }
    echo "production: DOWN"; exit 2
fi
# STEP=end without a session directory still restores; its restore.log goes to a scratch directory
[ -n "$OUT" ] || OUT=$(mktemp -d "${TMPDIR:-/tmp}/turn_ttft-refused.XXXXXX")
OUT=$(cd "$OUT" && pwd)
export WW_BENCH_OUT=$OUT
# shellcheck source=lib.sh
source "$HERE/lib.sh"
note() { echo "$(date -Is) $*" | tee -a "$OUT/runner.log"; }
held() { [ -f "$OUT/HELD" ] && cat "$OUT/HELD"; }
running() { docker ps -q -f "name=^$1\$" | grep -q .; }
STOPPED="" NOOP=""   # STOPPED: this step stopped production; NOOP: a step that touches nothing (report)
# on_exit: the end-of-step rule (header, "Production at the end of a step"): with a held boot running, production
# stays down (the hold's expiry restores it); CHAIN=1 after a successful step: down (<out>/CHAIN-DOWN records it); a
# refused step (exit 2) or report that stopped nothing, STEP=end excepted: untouched (after a CHAIN=1 step the line
# says why it is down); else the restore rule (lib.sh restore_at_exit) now. Every step prints `production: up|DOWN`
# as its last line; the protocol line goes last (S4).
on_exit() {
    local rc=$? why=""
    trap - EXIT; trap '' INT TERM HUP
    measure_close_windows   # lib.sh: no open timed window (the protocol line goes last, below)
    if [ -n "$(held 2>/dev/null)" ] && running "$SERVICE"; then
        if [ "$STEP" = end ] || [ "$rc" != 0 ]; then
            note "a held boot is still running: production not restored (STEP=release or STEP=end)"
        fi
    elif [ "$STEP" != end ] && [ "$rc" = 0 ] && [ -z "$NOOP" ] && [ "$CHAIN" = 1 ] && ! production_running; then
        why="CHAIN=1"
        echo "$(date -Is) STEP=$STEP" > "$OUT/CHAIN-DOWN"
        note "CHAIN=1: production stays down until the next step without CHAIN=1 or $PROD_REPO/tools/ww up"
    elif [ "$STEP" != end ] && { [ "$rc" = 2 ] || [ -n "$NOOP" ]; } && [ -z "$STOPPED" ]; then
        # refused (or report): this step changed nothing, so it neither stops nor starts production
        if [ -f "$OUT/CHAIN-DOWN" ] && ! production_running; then
            why="CHAIN=1 from the previous step"
            note "step $STEP changed nothing: production stays down (CHAIN=1 from the previous step," \
                 "$(cat "$OUT/CHAIN-DOWN")); the next step without CHAIN=1, STEP=end or $PROD_REPO/tools/ww up restores it"
        fi
    else
        restore_at_exit || note "RESTORE FAILED: production is not running (restore it by hand)"
    fi
    production_running && rm -f "$OUT/CHAIN-DOWN"
    auth_cleanup
    production_postcheck "$why"
    measure_clear   # lib.sh: the protocol line, last
    exit "$rc"
}
trap on_exit EXIT; HARNESS_RESTORE_ARMED=1   # lib.sh server_up: this handler applies the restore rule
trap 'exit 130' INT TERM HUP
[ -z "$REFUSE" ] || die "$REFUSE"
if [ "$STEP" = report ]; then
    NOOP=1; python3 -I "$HERE/turn_ttft_report.py" "$OUT"; exit $?
fi
[ -e "$OUT/FAULT" ] && [ "$STEP" != end ] && die "$OUT/FAULT exists ($(head -1 "$OUT/FAULT")): stopped session"
if [ "$STEP" != end ]; then   # end boots nothing: it needs no image
    [ -n "${WW_IMAGE:-}" ] || die "set WW_IMAGE to the engine image under test"
    command -v docker >/dev/null || die "docker not found"
    docker image inspect "$WW_IMAGE" >/dev/null 2>&1 || die "image $WW_IMAGE not found (build it first)"
    require_ww_image "$WW_IMAGE" || exit 2
fi
load_key || die "no API key (above)"
[ -f "$OUT/session.meta" ] || [ "$STEP" = end ] || { echo "start=$(date -Is)"; echo "image=$WW_IMAGE"
    echo "image_id=$(docker image inspect "$WW_IMAGE" --format '{{.Id}}')"
    echo "revision=$(docker image inspect "$WW_IMAGE" --format '{{index .Config.Labels "org.opencontainers.image.revision"}}')"
    echo "xid_before=$(xid_count)"; echo "home_free_before=$(df -B1 --output=avail "$HOME" | tail -1)"; } > "$OUT/session.meta"
metrics() { ww_curl -s -m 20 "$BASE/metrics"; }
mem_available() { awk '/^MemAvailable/ {print $2 * 1024}' /proc/meminfo; }

# release: end the held boot's hold, wait for warm_bracket.sh's exit trap (log saved, engine down), check faults.
# No DONE within 10 min: the hold is dead (killed without its trap) or stuck, so its engine goes down here (its log
# saved first), never left for the restore to meet on the cards (ops review pass 7, V2).
release() {
    local b; b=$(held) || return 0
    [ -n "$b" ] || return 0
    local d="$OUT/$b" i
    touch "$d/hold/RELEASE"
    for i in $(seq 1 120); do [ -e "$d/hold/DONE" ] && break; sleep 5; done
    if [ ! -e "$d/hold/DONE" ]; then
        note "$b: hold did not finish within 10 min (check $d/hold)"
        if running "$SERVICE"; then
            note "$b: taking the held engine ($SERVICE) down: its hold is dead or stuck"
            [ -e "$d/hold/session.server.log.gz" ] || docker logs -t "$SERVICE" 2>&1 | gzip > "$d/hold/session.server.log.gz"
            server_down
        fi
    fi
    local xa fatal xb; xa=$(xid_count)
    fatal=$("${PYG[@]}" scan "$d/hold/session.server.log.gz")
    { echo "xid_after=$xa"; echo "fatal=$fatal"; echo "released=$(date -Is)"; } >> "$d/meta"
    rm -f "$OUT/HELD"
    xb=$(sed -n 's/^xid_before=//p' "$d/meta" | head -1)
    note "$b: released (Xid $xb -> $xa, $fatal fatal line(s))"
    if [ "$xa" != "$xb" ] || [ "$fatal" != 0 ]; then
        echo "fault=1" >> "$d/meta"; echo "$b: Xid $xb -> $xa, $fatal fatal" > "$OUT/FAULT"; return 1
    fi
}
# fault MSG: stop the session (release, restore production)
fault() {
    note "STOP: $*"; echo "$*" >> "$OUT/FAULT"
    release || true
    exit 1   # the EXIT trap (on_exit) applies the restore rule
}
# take_gpu: before a step stops production: end the previous held boot, then hold the GPU job lock (lib.sh
# gpu_lock_take) for this step; the held warm_bracket.sh inherits it and keeps it after this step exits. A released
# hold's lock can outlive its DONE file for a moment (session J), hence the wait (<= 120 s). Held by another job: the
# step is refused (exit 75) before it stops anything. A session script that holds the lock itself is never refused.
take_gpu() {
    release || fault "previous boot faulted"
    gpu_lock_take 120 || exit 75
}
# boot_check NAME: refuse a boot before production is stopped (the callers run stop_production after it)
boot_check() {
    [ -e "$OUT/$1/meta" ] && die "$OUT/$1 exists: pick another BOOT= name"
    [ -n "$(held)" ] || ! running "$SERVICE" || die "a harness engine ($SERVICE) is already running outside this session"
}
# boot NAME ARM: start a held cold boot (warm_bracket.sh HOLD=1 PRIME=none) and wait until it serves
boot() {
    local name=$1 arm=$2 d="$OUT/$1"
    release || fault "previous boot faulted"
    running "$SERVICE" && die "a harness engine ($SERVICE) is already running outside this session"
    mkdir -p "$d/hold"
    local env; env="$TIMERS $(arm_env "$arm") ${EXTRA[*]}"
    { echo "arm=$arm"; echo "env=$env"; echo "xid_before=$(xid_count)"; echo "boot_start=$(date -Is)"
      echo "mem_available_before=$(mem_available)"; } > "$d/meta"
    note "$name: boot $arm ($env)"
    local t0; t0=$(date +%s)
    # HOLD_MEASURE=0: the steps below mark their own timed windows (lib.sh measure_begin), so builds
    # (tools/ww_build.sh) may run between them
    BOOT_ENV="$env" PRIME=none HOLD=1 HOLD_MEASURE=0 NO_RESTORE=1 RESTORE_IF_EXPIRED=1 HOLD_MAX_S=${HOLD_MAX_S:-3600} \
        STOP_PRODUCTION=1 WW_BENCH_OUT="$d/hold" setsid nohup env -u SHELLOPTS bash "$HERE/warm_bracket.sh" \
        > "$d/hold.out" 2>&1 < /dev/null &
    local i
    for i in $(seq 1 96); do
        [ -e "$d/hold/HOLDING" ] && break
        [ -e "$d/hold/DONE" ] && break
        sleep 5
    done
    if [ ! -e "$d/hold/HOLDING" ]; then
        echo "boot=failed" >> "$d/meta"; tail -5 "$d/hold.out" >&2
        [ -e "$d/hold/DONE" ] || touch "$d/hold/RELEASE"
        fault "$name: boot failed (see $d/hold.out)"
    fi
    echo "$name" > "$OUT/HELD"
    echo "boot_s=$(( $(date +%s) - t0 ))" >> "$d/meta"
    docker exec "$SERVICE" env | grep -E '^CUDA_|^WW_' | sort > "$d/env"
    metrics > "$d/boot.metrics.json"; free -b > "$d/boot.free.txt"
    local want; want=$(arm_env "$arm" | sed -n 's/.*WW_PREFIX_TURN_STEPS=\([01]\).*/\1/p')
    grep -q "^WW_PREFIX_TURN_STEPS=$want\$" "$d/env" || fault "$name: container env lacks WW_PREFIX_TURN_STEPS=$want"
    note "$name: serving after $(( $(date +%s) - t0 )) s"
}
# check NAME STEP T0: Xid / fatal lines since T0, container alive
check() {
    local name=$1 step=$2 t0=$3 d="$OUT/$1"
    docker logs -t --since "$t0" "$SERVICE" > "$d/$step.engine.log" 2>&1
    local fatal xa xb; fatal=$("${PYG[@]}" scan "$d/$step.engine.log"); xa=$(xid_count)
    python3 -I "$HERE/analysis/prefill_timing.py" "$d/$step.engine.log" --min-rows 128 > "$d/$step.prefill-timing.txt" 2>&1 || true
    gzip -f "$d/$step.engine.log"
    xb=$(sed -n 's/^xid_before=//p' "$d/meta" | head -1)
    { echo "fatal=$fatal"; echo "xid_after=$xa"; echo "end=$(date -Is)"; echo "mem_available_after=$(mem_available)"; } >> "$d/$step.meta"
    running "$SERVICE" || fault "$name $step: engine container gone"
    [ "$xa" = "$xb" ] && [ "$fatal" = 0 ] || fault "$name $step: Xid $xb -> $xa, $fatal fatal line(s)"
}
need_held() { # need_held ARM: the held boot's name (its arm must be ARM when ARM is given)
    local b; b=$(held) || die "no held boot: run STEP=boot first"
    [ -n "$b" ] || die "no held boot"
    running "$SERVICE" || fault "$b: held engine is not running"
    local a; a=$(sed -n 's/^arm=//p' "$OUT/$b/meta" | head -1)
    [ -z "$ARM" ] || [ "$ARM" = "$a" ] || die "held boot $b is arm $a, not $ARM"
    echo "$b"
}
flip() { # flip NAME STEP: SET= runtime flags on the held engine (idle)
    [ -n "$SET" ] || return 0
    local r; r=$(python3 -I "$HERE/warm_bracket.py" flip "S:$SET" --base "$BASE") || fault "$1 $2: flip $SET failed"
    echo "set=$SET" >> "$OUT/$1/$2.meta"; echo "flip=$r" >> "$OUT/$1/$2.meta"; note "$1 $2: flipped $SET -> $r"
}
resend() { # resend BOOT LABEL ARGS...: turn_ttft.py resend on the held boot
    local b=$1 label=$2; shift 2
    local t0; t0=$(date +%s)
    echo "start=$(date -Is)" > "$OUT/$b/resend-$label.meta"
    measure_begin "$b:resend-$label"   # lib.sh: timed window (tools/ww_build.sh freezes builds)
    timeout "$STEP_TIMEOUT" "${PY[@]}" resend --base "$BASE" --label "$label" --out "$OUT/$b/resend-$label.json" \
        --log-cmd "docker logs -t --since {since} $SERVICE" "$@" 2>> "$OUT/$b/resend-$label.err" | tee -a "$OUT/runner.log"
    echo "rc=${PIPESTATUS[0]}" >> "$OUT/$b/resend-$label.meta"
    measure_end
    check "$b" "resend-$label" "$t0"
}
pick_field() { # pick_field I FIELD: a field of pick I (1-based) of select-$KIND.json
    python3 -I -c 'import json,sys; r=json.load(open(sys.argv[1]))["requests"][int(sys.argv[2])-1]; print(r[sys.argv[3]])' \
        "$OUT/select-$KIND.json" "$1" "$2" 2>/dev/null
}

auth_header_file || die "cannot write the key header file" # tools/ww_env.sh (via lib.sh): the key for ww_curl, never on a command line
case $STEP in
boot)
    boot_check "${BOOT:-$ARM}"
    take_gpu; STOPPED=1; stop_production
    boot "${BOOT:-$ARM}" "$ARM" ;;
release)
    release || fault "release: fault on the held boot" ;;
select)
    if [ "$KIND" = own-exact ]; then
        "${PY[@]}" select --kind own-exact --src "$OUT/${SRC:-E}" --steps "${SRC_STEP:-g1,g2}" \
            --out "$OUT/select-own-exact.json" | tee -a "$OUT/runner.log"
    else
        "${PYG[@]}" select --kind turn --out "$OUT" --src "$OUT/${SRC:-B}" --steps "${SRC_STEP:-g1,g2}" | tee -a "$OUT/runner.log"
    fi ;;
pair)
    b=$(need_held "$ARM") || exit $?; d="$OUT/$b"; t0=$(date +%s); pl=$(pair_label)
    [ -e "$d/$pl.jsonl" ] && die "$d/$pl.jsonl exists"
    flip "$b" "$pl"
    echo "start=$(date -Is)" >> "$d/$pl.meta"
    metrics > "$d/$pl.metrics-before.json"
    note "$b: $pl (chain re-send of ${SRC:-B}/$TSET$HALF${MIN_GAP:+, gaps >= $MIN_GAP s})"
    measure_begin "$b:$pl"   # lib.sh: timed window
    timeout "$STEP_TIMEOUT" "${PY[@]}" chain --src "$OUT/${SRC:-B}" --step "$TSET$HALF" --base "$BASE" \
        ${MIN_GAP:+--min-gap "$MIN_GAP"} --log-cmd "docker logs -t --since {since} $SERVICE" > "$d/$pl.jsonl" 2> "$d/$pl.err"
    echo "rc=$?" >> "$d/$pl.meta"
    measure_end
    metrics > "$d/$pl.metrics-after.json"
    note "$b: $pl $(tail -1 "$d/$pl.err")"
    check "$b" "$pl" "$t0" ;;
cold|seed)
    if [ "$STEP" = seed ]; then PICK=${PICK:-1}; name="$ARM-seed"; else name="${BOOT:-$ARM${PICK:-$LABEL}}"; fi
    if [ -n "$KEY" ]; then k=$KEY; src=${SRC:-B}; sstep=${SRC_STEP:?SRC_STEP= required with KEY=}
    else
        [ -f "$OUT/select-$KIND.json" ] || die "no select-$KIND.json: run STEP=select${KIND:+ KIND=$KIND} first"
        k=$(pick_field "$PICK" key) || die "no pick $PICK in select-$KIND.json"
        src=${SRC:-$([ "$KIND" = own-exact ] && echo E || echo B)}; sstep=$(pick_field "$PICK" step)
    fi
    arm_env "$ARM" >/dev/null || die "unknown arm $ARM"
    boot_check "$name"
    take_gpu; STOPPED=1; stop_production
    boot "$name" "$ARM"
    if [ "$STEP" = seed ]; then
        args=(--temperature 1 --seed "$SEED"); [ "$ARM" = B ] && args+=(--prime-prev) || args+=(--expect-cold)
        resend "$name" seed --src "$OUT/$src" --step "$sstep" --key "$k" "${args[@]}"
    else
        resend "$name" "${LABEL:-cold}" --src "$OUT/$src" --step "$sstep" --key "$k" --expect-cold
    fi
    release || fault "$name: fault" ;;
guard)
    take_gpu; STOPPED=1; stop_production
    g="$OUT/guard-$ARM-$PHASE"; mkdir -p "$g"
    prime=warm; phases=$PHASE; [ "$PHASE" = prime ] && { prime=cold; phases=needle; }
    genv="$(arm_env "$ARM") ${EXTRA[*]}"; [ "${GUARD_TIMERS:-0}" = 1 ] && genv="$TIMERS $genv"
    xb=$(xid_count); note "guard-$ARM-$PHASE: warm_bracket.sh C (PRIME=$prime PHASES=$phases BOOT_ENV=$genv)"
    WW_BENCH_OUT="$g" PRIME=$prime PHASES=$phases BOOT_ENV="$genv" NO_RESTORE=1 STOP_PRODUCTION=1 \
        timeout "$STEP_TIMEOUT" env -u SHELLOPTS bash "$HERE/warm_bracket.sh" C > "$g/guard.out" 2>&1
    rc=$?; xa=$(xid_count)
    { echo "rc=$rc"; echo "xid_before=$xb"; echo "xid_after=$xa"; echo "mem_available_after=$(mem_available)"; } > "$g/guard.meta"
    note "guard-$ARM-$PHASE: rc=$rc"
    [ "$xa" = "$xb" ] || fault "guard-$ARM-$PHASE: Xid $xb -> $xa"
    [ "$rc" = 0 ] || { note "guard-$ARM-$PHASE: warm_bracket.sh exited $rc (see $g/guard.out)"; exit 1; } ;;
end)
    release || note "end: the held boot faulted (see FAULT)"
    if [ "${NO_RESTORE:-0}" != 1 ]; then
        # restore rule: lib.sh restore_at_exit (production down on the production host, whatever the state at the
        # session's start); on_exit runs it again (a no-op once production runs) for a step that fails after here
        restore_at_exit || true
        if production_running; then
            for i in $(seq 1 60); do docker logs "${WW_PROD_CONTAINER:-white-whale}" 2>&1 | grep -q '^serving' && break; sleep 5; done
            smoke=$(ww_curl -s -m 120 -H 'Content-Type: application/json' \
                "${LITELLM_BASE:-$BASE}/v1/chat/completions" \
                -d "{\"model\":\"${LITELLM_MODEL:-${WW_MODEL_ID:-DeepSeek V4.1 Flash}}\",\"max_tokens\":256,\"messages\":[{\"role\":\"user\",\"content\":\"Reply with exactly: pong\"}]}" \
                | python3 -I -c 'import json,sys; m=json.load(sys.stdin)["choices"][0]["message"]; print("pong" if "pong" in (m.get("content") or "").lower() else "no pong")' 2>/dev/null)
            note "production restored; smoke via ${LITELLM_BASE:-$BASE}: ${smoke:-failed}"
        else
            note "production is not running (decision and outcome in $OUT/restore.log)"
        fi
    fi
    rm -rf "$OUT"/*/hold/prefix-scratch "$OUT"/guard-*/prefix-scratch  # guard sessions keep their own tier
    echo "home_free_after=$(df -B1 --output=avail "$HOME" | tail -1)" >> "$OUT/session.meta"
    echo "end=$(date -Is)" >> "$OUT/session.meta"
    python3 -I "$HERE/turn_ttft_report.py" "$OUT" | tee -a "$OUT/runner.log" ;;
*)  # client step on the held boot
    b=$(need_held "$ARM") || exit $?; d="$OUT/$b"; t0=$(date +%s)
    r=${RUN:-$STEP}  # file label: RUN= lets one step run several times on the held boot
    case $r in */*|.*|"") die "RUN=$r: a plain file label" ;; esac
    [ -e "$d/$r.jsonl" ] && die "$d/$r.jsonl exists"
    flip "$b" "$r"
    echo "start=$(date -Is)" >> "$d/$r.meta"; echo "step=$STEP" >> "$d/$r.meta"
    echo "cmd=$(client_cmd "$STEP" "$d")" >> "$d/$r.meta"
    metrics > "$d/$r.metrics-before.json"
    note "$b: $STEP${RUN:+ as $r}"
    measure_begin "$b:$r"   # lib.sh: timed window
    # shellcheck disable=SC2046  # step_args is a word list
    timeout "$STEP_TIMEOUT" "${APP[@]}" --base "$BASE" $(step_args "$STEP") \
        --transcripts "$d/transcripts-$r" --log-cmd "docker logs -t --since {since} $SERVICE" \
        > "$d/$r.jsonl" 2> "$d/$r.err"
    echo "rc=$?" >> "$d/$r.meta"
    measure_end
    metrics > "$d/$r.metrics-after.json"
    note "$b: $r done ($(grep -m1 regime "$d/$r.err" | cut -c1-80))"
    check "$b" "$r" "$t0" ;;
esac
exit 0
