#!/bin/bash
# CPU-only replays for docs/notes/planning-gap-round2-2026-12-13.md (session H captures N2 / N7, kept in /tmp/vrc).
# Usage: env -u SHELLOPTS bash run_replays.sh [dir with N2.sqlite N7.sqlite]  (~4 min)
set -u
D=${1:-/tmp/vrc}
H="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
A="$H/../../../harness/analysis/nsys_host_replay.py"
PS='PDL_SET=^(mx_project|mx_sum|hop_.*|project.*|prepare.*|swiglu|scatter.*|reduce_rows.*|finish.*|rotate.*)$'
S="--scenario untraced --scenario P --scenario freeP --scenario freeSRP --scenario PR --scenario PX --scenario PT"
S="$S --scenario PE --scenario SP --scenario AP --scenario PG --scenario PGR --scenario PGRX --scenario freePX"
# shellcheck disable=SC2086
python3 -I "$A" "$D/N2.sqlite" $S GPU_SCALE=0.97 "$PS" FUSE_GROUPS=prep,dot,hop,entry,markov > "$H/N2.replay-r2.txt" 2>&1
# shellcheck disable=SC2086
python3 -I "$A" "$D/N7.sqlite" --scenario untraced --scenario P --scenario freeP --scenario PR --scenario PX \
    --scenario PG --scenario PGRX GPU_SCALE=0.985 "$PS" FUSE_GROUPS=prep,dot,hop,entry,markov > "$H/N7.replay-r2.txt" 2>&1
: > "$H/N2.replay-groups.txt"
for g in prep dense dot hop entry markov prep,dot,hop,entry,markov dense,dot,hop,entry,markov expert attn \
         dense,dot,hop,entry,markov,expert,attn; do
    python3 -I "$A" "$D/N2.sqlite" --scenario PG GPU_SCALE=0.97 "$PS" FUSE_GROUPS=$g | tail -2 >> "$H/N2.replay-groups.txt"
done
for u in 0.5 1 2; do
    python3 -I "$A" "$D/N2.sqlite" --scenario PG GPU_SCALE=0.97 "$PS" FUSE_GROUPS=dense FUSE_SUM_US=$u | tail -2 >> "$H/N2.replay-groups.txt"
done
for k in 1 10; do
    echo "X_CK=$k" >> "$H/N2.replay-groups.txt"
    python3 -I "$A" "$D/N2.sqlite" --scenario PX GPU_SCALE=0.97 "$PS" X_CK=$k | tail -1 >> "$H/N2.replay-groups.txt"
done
python3 -I "$H/comp.py" "$D/N2.sqlite" 60 60 > "$H/N2.components.txt"
python3 -I "$H/syncs.py" "$D/N2.sqlite" 60 60 > "$H/N2.roundtrips.txt"
python3 -I "$H/seq.py" "$D/N2.sqlite" 100 5,25 > "$H/N2.layer-sequence.txt"
