#!/bin/bash
# usage: stage.sh NAME IMAGE PLAN_FILE: one boot of the pinned-drafter-experts bracket (plan
# benchmarks/harness/plans/cmp-1214.md, Part 1; from session transient-headroom's stage.sh): production settings + harness
# pins, WW_PREFIX_TURN_STEPS=1 (production's schedule) and WW_COLD_PLAN=/plans/PLAN_FILE at boot, PRIME=cold (six cold
# 404k, coding prime, 25k prime), arm C phases c6,c1,25k (C6 / C1 404k against A1_TURN1, 25k against REF25); then hold.sh
# (planning greedy, planning C1 T = 1 at both seed bases, coding guard). A 1 s nvidia-smi sampler (memory.free on GPUs
# 1, 2) runs from boot to release, started directly and killed by its own PID.
. "$(dirname "$0")/bootlib.sh"
NAME=$1; IMG=$2; PLAN=$3
mkdir -p "$S/$NAME"
nvidia-smi --query-gpu=timestamp,index,memory.free --format=csv,noheader,nounits -i 1,2 -lms 1000 > "$S/$NAME/vram.csv" 2>&1 9>&- &
SP=$!
echo "$SP" > "$S/$NAME/sampler.pid"
stop_sampler() {
    kill "$SP" 2>/dev/null; sleep 1
    if kill -0 "$SP" 2>/dev/null; then kill -9 "$SP" 2>/dev/null; fi
    kill -0 "$SP" 2>/dev/null && blog "$NAME: sampler $SP STILL RUNNING" || blog "$NAME: sampler $SP stopped"
}
trap stop_sampler EXIT
boot "$NAME" "$IMG" "WW_PREFIX_TURN_STEPS=1 WW_COLD_PLAN=/plans/$PLAN" cold "c6,c1,25k" C
env -u SHELLOPTS bash "$S/hold.sh" "$S/$NAME" "$NAME" > "$S/$NAME.hold.out" 2>&1; rc=$?
finish "$NAME" $rc; rc=$?
stop_sampler; trap - EXIT
python3 -I "$S/vram_phases.py" "$S" "$NAME" >> "$S/run.log" 2>&1
exit $rc
