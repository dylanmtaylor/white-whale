#!/bin/bash
# usage: stage_f.sh IMAGE [extra BOOT_ENV...]: boot F (final settings) with a 1 s VRAM sampler on GPUs 1, 2 (min free
# per GPU over the six-404k prime, the C6 phases and the hold), then hold_f.sh.
. "$(dirname "$0")/bootlib.sh"
IMG=$1; shift
mkdir -p "$S/F"
( exec 9>&-; nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total --format=csv,noheader,nounits -i 1,2 -lms 1000 > "$S/F/vram.csv" 2>&1 ) &
SP=$!
boot F "$IMG" "WW_PREFIX_TURN_STEPS=1 $*" cold "c6,c1,25k,plan1" C
env -u SHELLOPTS bash "$S/hold_f.sh" "$S/F" > "$S/F.hold.out" 2>&1; rc=$?
finish F $rc; rc=$?
kill $SP 2>/dev/null
python3 -I - "$S/F/vram.csv" <<'PY' >> "$S/run.log" 2>&1
import sys, collections
mn = collections.defaultdict(lambda: (1e9, ""))
for l in open(sys.argv[1]):
    p = [x.strip() for x in l.split(",")]
    if len(p) != 4 or not p[2].isdigit():
        continue
    free = int(p[3]) - int(p[2])
    if free < mn[p[1]][0]:
        mn[p[1]] = (free, p[0])
print("F VRAM min free per GPU (MiB, nvidia-smi 1 s):", {k: v for k, v in sorted(mn.items())})
PY
exit $rc
