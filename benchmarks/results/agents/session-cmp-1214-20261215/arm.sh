#!/bin/bash
# Part 2 arm (from session V's session.sh loop body): usage arm.sh LABEL native|vllm [VAR=VAL ...] (e.g. QUALITY=1,
# WW_IMAGE=..., NATIVE_FLAGS_FILE=...). Refuses when /home has < 80 GiB free; waits for GPUs 1, 2 to have no compute
# process; runs cmp/final.sh (one fresh boot, session V's fixtures); afterwards makes sure no vLLM container is left.
# Exit status: final.sh's rc, or 5 on a fault (Xid change, fatal log line, hang, dead container), so the session queue
# stops and the driver restores production.
S=$(cd "$(dirname "$0")" && pwd); O=$S/cmp
label=$1; engine=$2; shift 2
log() { echo "$(date -Is) $*" >> "$S/run.log"; }
free_g() { df --output=avail -BG /home | tail -1 | tr -d ' G'; }
vllm_down() {
    docker ps -aq -f name='^dsv41-flash-exl3$' | grep -q . || return 0
    log "vLLM container dsv41-flash-exl3 still present: stopping and removing it"
    docker stop -t 240 dsv41-flash-exl3 >/dev/null 2>&1; docker rm dsv41-flash-exl3 >/dev/null 2>&1
}
[ "$(free_g)" -ge 80 ] || { log "arm $label refused: /home free $(free_g)G < 80G"; exit 4; }
apps=
for _ in $(seq 1 30); do apps=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader -i 1,2); [ -z "$apps" ] && break; sleep 2; done
log "begin $label $engine [$*]; gpu1/2 apps: [${apps}] home_free=$(free_g)G xid=$(journalctl -k -b 2>/dev/null | grep -ci xid)"
env "$@" env -u SHELLOPTS bash "$O/final.sh" "$label" "$engine"; rc=$?
vllm_down
log "end $label rc=$rc fault=$([ -e "$O/FAULT-$label" ] && echo 1 || echo 0) $(grep -E 'prime_wall_s|client_failures|xid_after|env_unexpected_diff|engram_resident|quality_rc|qneedles' "$O/$label.meta" | tr '\n' ' ') home_free=$(free_g)G"
[ -e "$O/FAULT-$label" ] && exit 5
exit $rc
