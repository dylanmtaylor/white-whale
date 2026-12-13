#!/bin/bash
# vllm_nsys_arm.sh <label>: one nsys capture of vLLM's planning C1 T = 1 decode step, as an arm of vllm_reference.sh
# ("<label>|!env -u SHELLOPTS bash $H/vllm_nsys_arm.sh <label>") on a vLLM boot with VLLM_EXTRA_COMPOSE=nsys-vllm.yml.
# Plan: plans/planning-gap-round2.md step 1. Untested when written (CPU-only design study, 2026-12-13).
#
#   1. app_build.py planning half A at T = 1, seed base 1000 (the White Whale planning-gap fixture), in the background
#   2. after DELAY s (default 90: well inside the first task's decode at ~188 tok/s), `nsys start` for DUR s (4)
#   3. `nsys stop`, then wait for the client (TIMEOUT s, default 420) and kill it if it is still running
# Environment from vllm_reference.sh: BASE, API_KEY, O (the session dir, mounted at /out in the container).
# Output: $O/<label>.nsys-rep (export to SQLite on the host after the run: nsys export -t sqlite), <label>.jsonl
# (the client's per-task records), <label>.capture.log (timestamps; the window's step count comes from the trace).
set -u
label=${1:?label}
: "${BASE:?}" "${O:?}"
H="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_T="$H/../../tools"
VS=dsv41-flash-exl3
CTK=${CTK:-'{"thinking": true, "reasoning_effort": "high"}'}
log() { echo "$(date -Is) $*" >> "$O/$label.capture.log"; }
log "client start"
timeout "${TIMEOUT:-420}" env -C "$REPO_T" uv run -q --with tokenizers==0.22.2 python app_build.py --base "$BASE" \
    --tasks plan-configurator-state,plan-rust-async --temperature 1 --seed-base 1000 \
    --chat-template-kwargs "$CTK" > "$O/$label.jsonl" 2> "$O/$label.client.err" &
cl=$!
sleep "${DELAY:-90}"
log "nsys start"
docker exec "$VS" /opt/nsys/target-linux-x64/nsys start --session=vllm --sample=none --cpuctxsw=none \
    -o "/out/$label" --force-overwrite=true >> "$O/$label.capture.log" 2>&1
sleep "${DUR:-4}"
docker exec "$VS" /opt/nsys/target-linux-x64/nsys stop --session=vllm >> "$O/$label.capture.log" 2>&1
log "nsys stop"
wait "$cl"
log "client rc=$?"
