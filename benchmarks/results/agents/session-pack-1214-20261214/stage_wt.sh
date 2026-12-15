#!/bin/bash
# Width boot arm + runtime policy arms on the same held engine. usage: stage_wt.sh NAME ARMS_FILE [BOOT_ENV...]
# Boot as stage_w.sh (production settings + harness pins + BOOT_ENV, PRIME=cold, arm C with c6,c1,25k,plan1), hold_i.sh
# without the greedy digests (T = 1 controls + coding guard), then hold_tune.sh with the arms in ARMS_FILE.
. "$(dirname "$0")/bootlib.sh"
NAME=$1; AF=$2; shift 2
boot "$NAME" "${IMG:-white-whale:19d0c0f}" "$*" cold "c6,c1,25k,plan1" C
env -u SHELLOPTS KEEP_HOLD=1 SKIP_GREEDY=1 GROUNDING=0 bash "$S/hold_i.sh" "$S/$NAME" "$NAME" > "$S/$NAME.hold.out" 2>&1; rc=$?
if [ $rc = 0 ]; then
    mapfile -t ARMS < "$S/$AF"
    env -u SHELLOPTS bash "$S/hold_tune.sh" "$S/$NAME" "${ARMS[@]}" > "$S/$NAME.tune.out" 2>&1; rc=$?
fi
touch "$S/$NAME/RELEASE"
finish "$NAME" $rc
