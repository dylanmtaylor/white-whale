#!/bin/bash
# usage: stage_i.sh NAME [record|-] [grounding|-] [BOOT_ENV...]
# Identity / control boot (production settings + harness pins, PRIME=cold, arm C with phases PH, default
# c6,c1,25k,plan1,needle), then hold_i.sh. record: WW_REF_RECORD=1 (the 1214 references are recorded).
# grounding: hold_i.sh also runs the grounding goldens. Further arguments: BOOT_ENV (e.g. WW_COLD_PLAN=/plans/x.json).
. "$(dirname "$0")/bootlib.sh"
NAME=$1; REC=${2:--}; GR=${3:--}; shift 3 2>/dev/null; BENV="$*"
[ "$REC" = record ] && BOOT_EXTRA="WW_REF_RECORD=1"
G=0; [ "$GR" = grounding ] && G=1
boot "$NAME" "${IMG:-white-whale:19d0c0f}" "$BENV" cold "${PH:-c6,c1,25k,plan1,needle}" C
env -u SHELLOPTS GROUNDING=$G SKIP_GREEDY=${SKIP_GREEDY:-0} bash "$S/hold_i.sh" "$S/$NAME" "$NAME" > "$S/$NAME.hold.out" 2>&1
finish "$NAME" $?
