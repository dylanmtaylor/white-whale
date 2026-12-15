#!/bin/bash
# usage: stage_e.sh NAME IMAGE MODE: an end-to-end batch-vs-solo boot (PRIME=none), then hold_e.sh.
. "$(dirname "$0")/bootlib.sh"
NAME=$1; IMG=$2; MODE=$3
mkdir -p "$S/$NAME"
boot "$NAME" "$IMG" "" none "c6"
env -u SHELLOPTS bash "$S/hold_e.sh" "$S/$NAME" "$NAME" "$MODE" > "$S/$NAME.hold.out" 2>&1; rc=$?
finish "$NAME" $rc
