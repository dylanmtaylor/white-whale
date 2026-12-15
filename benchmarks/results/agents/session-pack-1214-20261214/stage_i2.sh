#!/bin/bash
# I2: identity check boot (frozen 1214 references, production settings + harness pins) = hold_i.sh (greedy digests,
# grounding, T = 1 controls, coding guard), then the drafter tuning arms (hold_tune.sh) on the same held engine.
# usage: stage_i2.sh [ARMS_FILE]  (default tune_arms.txt: one arm per line)
. "$(dirname "$0")/bootlib.sh"
boot I2 "${IMG:-white-whale:19d0c0f}" "" cold "c6,c1,25k,plan1,needle" C
env -u SHELLOPTS KEEP_HOLD=1 bash "$S/hold_i.sh" "$S/I2" I2 > "$S/I2.hold.out" 2>&1; rc=$?
if [ $rc = 0 ]; then
    mapfile -t ARMS < "$S/${1:-tune_arms.txt}"
    env -u SHELLOPTS bash "$S/hold_tune.sh" "$S/I2" "${ARMS[@]}" > "$S/I2.tune.out" 2>&1; rc=$?
fi
touch "$S/I2/RELEASE"
finish I2 $rc
