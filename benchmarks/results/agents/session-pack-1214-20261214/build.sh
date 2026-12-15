#!/bin/bash
# Image build through the wrapper (memory-capped, freezes in timed windows). usage: build.sh [TAG]; LATEST is never set.
S=$(cd "$(dirname "$0")" && pwd)
cd /tmp/ww-1214 || exit 2
log() { echo "$(date -Is) $*" | tee -a "$S/run.log"; }
log "build start: HEAD $(git rev-parse --short=8 HEAD), dirty: $(git status --porcelain | grep -v '^??' | wc -l) tracked changes"
t0=$(date +%s)
env -u LATEST -u SHELLOPTS bash tools/ww_build.sh deploy/build-image.sh host ${1:-} > "$S/build${1:+-${1//[:\/]/_}}.log" 2>&1; rc=$?
log "build rc=$rc in $(( $(date +%s) - t0 )) s: $(tail -3 "$S/build${1:+-${1//[:\/]/_}}.log" | tr '\n' '|' | cut -c1-400)"
docker images --format '{{.Repository}}:{{.Tag}} {{.ID}} {{.CreatedSince}}' | grep '^white-whale' | head -5 | tee -a "$S/run.log"
exit $rc
