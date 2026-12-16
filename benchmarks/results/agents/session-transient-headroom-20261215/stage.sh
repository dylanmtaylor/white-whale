#!/bin/bash
# usage: stage.sh NAME IMAGE FLOOR_MIB: one boot of the transient-floor bracket (plan
# benchmarks/harness/plans/transient-floor.md): production settings + harness pins, WW_PREFIX_TURN_STEPS=1 and
# WW_MOE_HEADROOM_MIB=1536 (production; the harness production.env still has 1024) and WW_TRANSIENT_FLOOR_MIB=FLOOR at boot, PRIME=cold (six cold 404k, coding prime, 25k prime), arm C phases c6,c1,25k;
# then hold.sh. A 1 s nvidia-smi sampler (timestamp, index, memory.free on GPUs 1, 2) runs from boot to release: it is
# started directly (its own PID, not a subshell's) and killed by PID at the end and on any exit.
. "$(dirname "$0")/bootlib.sh"
NAME=$1; IMG=$2; FLOOR=$3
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
boot "$NAME" "$IMG" "WW_PREFIX_TURN_STEPS=1 WW_MOE_HEADROOM_MIB=${HEADROOM:-1536} WW_TRANSIENT_FLOOR_MIB=$FLOOR" cold "c6,c1,25k" C
env -u SHELLOPTS bash "$S/hold.sh" "$S/$NAME" "$NAME" > "$S/$NAME.hold.out" 2>&1; rc=$?
finish "$NAME" $rc; rc=$?
stop_sampler; trap - EXIT
python3 -I "$S/vram_phases.py" "$S" "$NAME" >> "$S/run.log" 2>&1
exit $rc
