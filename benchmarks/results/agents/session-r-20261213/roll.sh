#!/bin/bash
# Session R end: wait for the PDL bracket's restore, then (production idle) racecheck with production down, then roll
# production onto white-whale:32cd104 (latest + the deprecated alias moved), tools/ww up, verify. Settings unchanged.
cd /home/theo/llm/white-whale || exit 2
S=$PWD/benchmarks/results/agents/session-r-20261213
log() { echo "$(date -Is) $*" >> "$S/roll.log"; }
for _ in $(seq 1 120); do [ -e "$S/PB/DONE" ] && break; sleep 30; done
[ -e "$S/PB/DONE" ] || { log "bracket not done"; exit 1; }
for _ in $(seq 1 60); do flock -n /tmp/ds4-gpu-job.lock true && break; sleep 5; done
sleep 30
rm -rf "$S/PB/prefix-scratch"
log "bracket DONE=$(cat "$S/PB/DONE"); production: $(docker ps --format '{{.Names}} {{.Image}}' | grep '^white-whale ')"
for _ in $(seq 1 60); do python3 -I "$S/idle_check.py" >> "$S/roll.idle.log" 2>&1 && break; sleep 30; done
python3 -I "$S/idle_check.py" > /dev/null 2>&1 || { log "production busy for 30 min"; exit 3; }
python3 tools/ww down >> "$S/roll.log" 2>&1
log "racecheck"
env -u SHELLOPTS bash "$S/pdl_race.sh" >> "$S/roll.log" 2>&1
docker tag white-whale:32cd104 white-whale:latest
docker tag white-whale:32cd104 ds4-flash-rs:ww-env-latest
log "latest -> $(docker image inspect white-whale:latest --format '{{.Id}}' | cut -c1-19)"
python3 tools/ww up >> "$S/roll.log" 2>&1
log "ww up rc=$?; $(docker ps --format '{{.Names}} {{.Image}} {{.Status}}' | grep '^white-whale ')"
