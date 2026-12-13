#!/usr/bin/env bash
# Replay of session Z's NT2 capture (planning C1 T = 1, image 7e6a429) for WW_RESIDENT_DISPATCH
# (docs/notes/resident-dispatch-2026-12-13.md): the route read-back removed (R) at a swept device-side cost
# R_EXPERT_US per expert-projection kernel in the target layers, alone (PR) and with the built fusion groups (PGR).
# usage: run_replay.sh <nsys_host_replay.py> <NT2.sqlite> <out dir>   (~1 min per run, CPU only)
set -u
TOOL=$1
DB=$2
OUT=$3
mkdir -p "$OUT"
for scale in 0.825 0.92; do
  for us in 0 1 2 4; do
    f="$OUT/NT2.replay-dispatch-r$us-g$scale.txt"
    echo "$(date -Is) start r$us $scale" >> "$OUT/log"
    nice -n 10 python3 -I "$TOOL" "$DB" --scenario P --scenario PR --scenario PG --scenario PGR \
      FUSE_GROUPS=prep,hopb,entryb FUSE_LAYERS=1 R_EXPERT_US=$us GPU_SCALE=$scale > "$f" 2>&1
    echo "$(date -Is) rc=$? r$us $scale" >> "$OUT/log"
  done
done
echo ALLDONE >> "$OUT/log"
