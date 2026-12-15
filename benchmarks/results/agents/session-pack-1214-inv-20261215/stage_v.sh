#!/bin/bash
# usage: stage_v.sh NAME IMAGE [BOOT_ENV...]: one VRAM-bracket boot (plan benchmarks/harness/plans/pack-1214-inv.md):
# production settings + harness pins, WW_PREFIX_TURN_STEPS=1 at boot (as boot F of session pack-1214), PRIME=cold,
# arm C phases c6,c1; then hold_v.sh. A 1 s nvidia-smi sampler (memory.free, used, total on GPUs 1, 2) runs from boot
# to release.
. "$(dirname "$0")/bootlib.sh"
NAME=$1; IMG=$2; shift 2
mkdir -p "$S/$NAME"
( exec 9>&-; nvidia-smi --query-gpu=timestamp,index,memory.free,memory.used,memory.total --format=csv,noheader,nounits -i 1,2 -lms 1000 > "$S/$NAME/vram.csv" 2>&1 ) &
SP=$!
boot "$NAME" "$IMG" "WW_PREFIX_TURN_STEPS=1 $*" cold "c6,c1" C
env -u SHELLOPTS bash "$S/hold_v.sh" "$S/$NAME" "$NAME" > "$S/$NAME.hold.out" 2>&1; rc=$?
finish "$NAME" $rc; rc=$?
kill $SP 2>/dev/null
python3 -I "$S/vram_phases.py" "$S" "$NAME" >> "$S/run.log" 2>&1
exit $rc
