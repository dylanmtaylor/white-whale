#!/bin/bash
# profile.sh <label> [ENV=VAL...]
# Nsight Systems capture (CUDA API + kernels + NVTX, CUDA API backtraces) of DUR seconds of
# 6 x ~400k decode, starting DELAY seconds after the contexts begin priming. The default 218 s
# lands ~15 s into the first decode wave; captures earlier than that overlap the wave-start
# prefix restores and mix prompt work into the decode profile.
#   NSYS_DIR  Nsight Systems install mounted into the container (see nsys.yml)
# Output: $OUT/<label>.nsys-rep and .sqlite; analyse with analysis/nsys_*.py
H="$(dirname "$0")"; source "$H/lib.sh"
# end of run, also on error or signal: harness engine down, lib.sh restore_at_exit (NO_RESTORE=1 skips), then the
# `production: up|DOWN` line
trap 'server_down; restore_at_exit; production_postcheck' EXIT
trap 'exit 130' INT TERM HUP
label=$1; shift
export WW_EXTRA_COMPOSE="-f $H/nsys.yml"
server_up WW_NVTX=1 "$@" || exit 1
# client start to the end of its waves (the capture sits inside): one timed window
measure_begin "$label"   # lib.sh: timed window (tools/ww_build.sh freezes builds)
python3 "$REPO/tools/long_ctx_decode.py" --base "$BASE" --seed $((RANDOM+6000000)) --words "${WORDS:-127000}" --waves 3 > "$OUT/$label-ld.jsonl" 2>&1 &
sleep "${DELAY:-218}"
docker exec "$SERVICE" /opt/nsys/target-linux-x64/nsys start --session=ds4 --sample=none -o "/out/$label" --force-overwrite=true
sleep "${DUR:-6}"
docker exec "$SERVICE" /opt/nsys/target-linux-x64/nsys stop --session=ds4 >/dev/null
kill %1 2>/dev/null; wait
measure_end
server_down
nsys export -t sqlite -o "$OUT/$label.sqlite" --force-overwrite=true "$OUT/$label.nsys-rep" >/dev/null 2>&1
for a in nsys_busy nsys_gap_api nsys_dep_gaps; do python3 "$H/analysis/$a.py" "$OUT/$label.sqlite"; done | tee "$OUT/$label.analysis.txt"
