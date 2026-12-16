#!/bin/bash
# Part 1 step 2, stats boot ST (from session pack-1214's stage_st.sh): production settings + harness pins, with
# WW_PREFIX_TURN_STEPS=1 (production's schedule, as the bracket boots) and WW_EXPERT_STATS=/prefix/expert-stats.json at
# boot, PRIME=none, held; then hold_st.sh. usage: stage_st.sh IMAGE
. "$(dirname "$0")/bootlib.sh"
boot ST "$1" "WW_PREFIX_TURN_STEPS=1 WW_EXPERT_STATS=/prefix/expert-stats.json" none ""
env -u SHELLOPTS bash "$S/hold_st.sh" "$S/ST" > "$S/ST.hold.out" 2>&1
finish ST $?
