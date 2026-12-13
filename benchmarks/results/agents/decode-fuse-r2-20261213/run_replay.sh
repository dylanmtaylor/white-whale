#!/usr/bin/env bash
# Replay of session Z's NT2 capture with the built WW_DECODE_FUSE groups.
set -u
TOOL=$1
DB=$2
OUT=$3
mkdir -p "$OUT"
for scale in 0.825 0.92; do
  for groups in prep hopb entryb prep,hopb,entryb; do
    f="$OUT/NT2.replay-fuse${TAG:-}-$groups-g$scale.txt"
    echo "$(date -Is) start $groups $scale" >> "$OUT/log"
    nice -n 10 python3 -I "$TOOL" "$DB" --scenario P --scenario PG --scenario PR --scenario PGR \
      FUSE_GROUPS=$groups GPU_SCALE=$scale ${EXTRA:-} > "$f" 2>&1
    echo "$(date -Is) rc=$? $groups $scale" >> "$OUT/log"
  done
done
echo ALLDONE >> "$OUT/log"
