#!/bin/bash
# Session Q step 4 orchestrator (benchmarks/harness/plans/expert-balance.md, review section 6). PART selects:
#   tests  : wait idle, stop production, cuda_expert_balance_identity with the synthetic plan (tools/test_gpu.sh
#            flags) and again with the production collect flags; production restored at the end (ww up).
#   stats  : WW_EXPERT_STATS boot (PRIME=none, held) + s4_stats.sh; production restored by the trap.
#   plan   : WW_BALANCE_PLAN boot (PRIME=warm, guards C B C with c6,c1,25k,plan1) + s4_hold.sh.
#   noplan : production-flag control boot (PRIME=warm, C C with c6,c1,25k): the replica-cost control (review M1).
ROOT=/home/theo/llm/white-whale; cd "$ROOT" || exit 2
S=$ROOT/benchmarks/results/agents/session-q-20261212; PART=$1
log() { echo "$(date -Is) [$PART] $*" >> "$S/step4.log"; }
for i in $(seq 1 60); do python3 -I "$S/idle_check.py" >> "$S/step4.log" 2>&1 && break; sleep 30; done
python3 -I "$S/idle_check.py" > /dev/null 2>&1 || { log "production busy for 30 min: giving up"; exit 3; }
IMG=white-whale:cc596d8
case $PART in
tests)
    python3 tools/make_balance_plan.py --synthetic 8 --cold plans/cold-local.json --out /tmp/balance-synth.json >> "$S/step4.log" 2>&1
    STOP=1 BALANCE_PLAN=/tmp/balance-synth.json env -u SHELLOPTS bash "$S/gpu_tests.sh" balance-synth; r1=$?
    log "balance-synth rc=$r1"
    r2=99
    if [ $r1 = 0 ]; then BALANCE_PLAN=/tmp/balance-synth.json env -u SHELLOPTS bash "$S/gpu_tests.sh" balance-prod; r2=$?; fi
    log "balance-prod rc=$r2"
    python3 tools/ww up >> "$S/step4.log" 2>&1; log "production: $(docker ps --format '{{.Names}} {{.Image}} {{.Status}}' | grep '^white-whale ')" ;;
stats)
    WW_IMAGE=$IMG STOP_PRODUCTION=1 HOLD=1 PRIME=none BOOT_ENV="WW_EXPERT_STATS=/prefix/expert-stats.json" \
        RESTORE_IF_EXPIRED=1 HOLD_MAX_S=5400 WW_BENCH_OUT=$S/S4stats \
        setsid nohup env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh > "$S/S4stats.out" 2>&1 < /dev/null &
    sleep 20
    env -u SHELLOPTS bash "$S/s4_stats.sh" "$S/S4stats" > "$S/s4_stats.out" 2>&1; log "s4_stats rc=$?"
    for _ in $(seq 1 120); do [ -e "$S/S4stats/DONE" ] && break; sleep 10; done ;;
plan)
    WW_IMAGE=$IMG STOP_PRODUCTION=1 HOLD=1 PRIME=warm BOOT_ENV="WW_BALANCE_PLAN=/plans/balance-planning.json" \
        PHASES=c6,c1,25k,plan1 RESTORE_IF_EXPIRED=1 HOLD_MAX_S=16200 WW_BENCH_OUT=$S/S4plan \
        setsid nohup env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh C B:WW_EXPERT_BALANCE=1 C \
        > "$S/S4plan.out" 2>&1 < /dev/null &
    sleep 20
    env -u SHELLOPTS bash "$S/s4_hold.sh" "$S/S4plan" > "$S/s4_hold.out" 2>&1; log "s4_hold rc=$?"
    for _ in $(seq 1 120); do [ -e "$S/S4plan/DONE" ] && break; sleep 10; done ;;
noplan)
    WW_IMAGE=$IMG STOP_PRODUCTION=1 PRIME=warm PHASES=c6,c1,25k WW_BENCH_OUT=$S/S4noplan \
        env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh C C > "$S/S4noplan.out" 2>&1 < /dev/null ;;
*) log "unknown part"; exit 64 ;;
esac
log "done; production: $(docker ps --format '{{.Names}} {{.Image}}' | grep '^white-whale ')"
