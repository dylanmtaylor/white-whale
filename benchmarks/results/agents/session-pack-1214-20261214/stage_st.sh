#!/bin/bash
# Stats boot ST (PRIME=none, held) + hold_st.sh.
. "$(dirname "$0")/bootlib.sh"
boot ST "${IMG:-white-whale:19d0c0f}" "WW_EXPERT_STATS=/prefix/expert-stats.json" none ""
env -u SHELLOPTS bash "$S/hold_st.sh" "$S/ST" > "$S/ST.hold.out" 2>&1
finish ST $?
