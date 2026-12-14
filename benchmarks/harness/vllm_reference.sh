#!/bin/bash
# vllm_reference.sh <out-dir>: vLLM reference run of the app-building fixture (tools/app_build.py) and the cold
# six-edit fan-out (tools/edit_scaling.py) on the vLLM recipe (service dsv41-flash-exl3), for the White Whale
# comparison (benchmarks/reports/vllm-planning-reference-20261211.md). Run with nohup; restores production on EXIT.
#
#   1. stop production (lib.sh stop_production; the inference GPUs must then be free), boot VLLM_COMPOSE (a compose
#      file of the vLLM recipe, e.g. a scratch copy made by drafter_diff/make_compose.py) with a fresh, empty LMCache
#      disk dir for this run only (deleted at the end), wait for /v1/models
#   2. warm-up: one short thinking request with the app tools (vLLM compiles kernels on first use)
#   3. the arms in ARMS (default below), each `app_build.py <args>` with vLLM's /metrics (Prometheus, vllm:* lines)
#      saved before and after (spec-decode counters: drafts, draft tokens, accepted tokens, accepted per position)
#   4. EXIT: logs, compose down, LMCache dir removed, Xid count, restore_production (tools/ww up) whenever production
#      is down (lib.sh restore_at_exit; NO_RESTORE=1 or RESTORE=0 skip), last line `production: up|DOWN`
#
# vLLM's DeepSeek encoder reads thinking and effort from chat_template_kwargs (not `thinking`), so every app arm sends
# CTK (default '{"thinking": true, "reasoning_effort": "high"}', the Pi launcher's default for this model).
# Arms: "name|app_build args" lines; the special arm "edits6" runs edit_scaling.py --clients 6 --waves 1; an arm
# "name|!command" runs a shell command against the server (BASE, API_KEY, AUTH_HDR, O exported, and lib.sh ww_curl;
# stdout to <out>/<name>.out; call the server with ww_curl, never with the key on a command line).
# Environment: VLLM_COMPOSE (required: the vLLM recipe's compose file, service and container dsv41-flash-exl3, port
# $WW_PORT, LMCache disk tier under ~/.cache/dsv41-flash-exl3), VLLM_PROJECT_DIR (default: VLLM_COMPOSE's directory,
# whose .env compose reads for its key), VLLM_PROJECT (default: that directory's name, compose's own default), ARMS,
# CTK, RESTORE=0 to leave vLLM up, VLLM_EXTRA_COMPOSE (space-separated extra compose files, e.g. nsys-vllm.yml).
set -u
O=$(mkdir -p "$1" && cd "$1" && pwd)
export WW_BENCH_OUT=$O
H="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$H/lib.sh"
REPO_T="$REPO/tools"
VC=${VLLM_COMPOSE:?set VLLM_COMPOSE to the vLLM recipe compose file (service dsv41-flash-exl3)}
VS=dsv41-flash-exl3
# project directory (its .env supplies the key compose interpolates); also set it for a scratch copy of the compose
# file kept elsewhere (drafter-diff probe: benchmarks/harness/drafter_diff/make_compose.py)
VPD=${VLLM_PROJECT_DIR:-$(cd "$(dirname "$VC")" && pwd)}
# compose's default project for a file without `name:` is its directory's name
VP=${VLLM_PROJECT:-$(basename "$VPD")}
LMC=lmcache-vref-$(date +%Y%m%d%H%M%S)
VO=$O/vllm-lmcache.yml
# VLLM_EXTRA_COMPOSE: more compose files for the vLLM service, e.g. "$H/nsys-vllm.yml" (the planning-gap round 2 trace,
# plans/planning-gap-round2.md step 1): passed as extra -f arguments after the LMCache override
VX=""
for f in ${VLLM_EXTRA_COMPOSE:-}; do VX="$VX -f $f"; done
CTK=${CTK:-'{"thinking": true, "reasoning_effort": "high"}'}
ARMS=${ARMS:-"plan-t0|--tasks planning
plan-t1-s1000|--tasks planning --temperature 1 --seed-base 1000
plan-t1-s20261210|--tasks planning --temperature 1 --seed-base 20261210
code-t0|--tasks default
code-t1-s20261210|--tasks default --temperature 1 --seed-base 20261210
plan-c3-t1-s1000|--tasks planning --clients 3 --temperature 1 --seed-base 1000
edits6|"}
load_key || exit 2
UV="uv run -q --with tokenizers==0.22.2 python"
stamp() { echo "$1 $(date -Is)" | tee -a "$O/meta"; }
prom() { ww_curl -s -m 20 "$BASE/metrics" | grep -E '^vllm:' | grep -v '_created' > "$O/prom-$1.txt"; }
alive() { docker ps -q -f "name=^$VS\$" | grep -q .; }
xb=$(xid_count)
finish() {
    stamp end_start
    [ -n "${vs:-}" ] && kill "$vs" 2>/dev/null
    docker logs -t $VS > "$O/server.log" 2>&1
    docker cp $VS:/root/.cache/lmcache-server.log "$O/lmcache-server.log" >/dev/null 2>&1
    docker compose -p "$VP" --project-directory "$VPD" -f "$VC" -f "$VO" $VX down --timeout 240 >> "$O/meta" 2>&1
    du -sh "$HOME/.cache/dsv41-flash-exl3/$LMC" >> "$O/meta" 2>&1
    docker run --rm -v "$HOME/.cache/dsv41-flash-exl3:/c" alpine:3 rm -rf "/c/$LMC"
    echo "lmcache_dir_removed=$([ -e "$HOME/.cache/dsv41-flash-exl3/$LMC" ] && echo no || echo yes)" >> "$O/meta"
    xa=$(xid_count); echo "xid_before=$xb xid_after=$xa" >> "$O/meta"
    # lib.sh restore_at_exit: the end-of-run rule (NO_RESTORE=1 skips); RESTORE=0 (also set when the GPUs stay busy)
    # leaves vLLM / the other server alone
    if [ "${RESTORE:-1}" = 1 ]; then stamp restore_start; restore_at_exit; stamp restore_done
    else echo "$(date -Is) vllm_reference.sh $$: RESTORE=0: production not restored" >> "$O/restore.log"; fi
    scrub_key "$O"/*   # lib.sh: the key never goes to grep / sed arguments
    gzip -f "$O/server.log"
    stamp done
    auth_cleanup
    production_postcheck
    touch "$O/DONE"
}
gpu_lock_take || exit 75   # lib.sh: the GPU job lock, before the trap (a refused run touches nothing)
trap finish EXIT; HARNESS_RESTORE_ARMED=1   # lib.sh server_up: this handler applies the restore rule
auth_header_file || exit 2  # tools/ww_env.sh (via lib.sh): the key for ww_curl, never on a command line
{
    echo "start $(date -Is) harness=$(git -C "$REPO" rev-parse --short HEAD) xid_before=$xb"
    echo "image=$(docker compose -p "$VP" --project-directory "$VPD" -f "$VC" config --images 2>/dev/null | head -1) image_id=$(docker image inspect dsv41-flash-1017-exl3-3bpw-sm120-lmcache --format '{{.Id}}') compose=$VC sha256=$(sha256sum "$VC" | cut -c1-16) lmcache_dir=/root/.cache/$LMC"
    echo "ctk=$CTK"
} > "$O/meta"
[ -e "$HOME/.cache/dsv41-flash-exl3/$LMC" ] && { echo "lmcache dir exists" >> "$O/meta"; exit 2; }
stamp stop_production; stop_production
# the stopped engine's processes can hold the GPUs for a few seconds (as warm_bracket.sh: up to 60 s)
for _ in $(seq 1 30); do
    apps=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader -i "${WW_GPUS:-1,2}" 2>/dev/null)
    [ -z "$apps" ] && break; sleep 2
done
# another server holds them: do not restore production onto busy GPUs on exit either
[ -z "$apps" ] || { echo "inference GPUs ${WW_GPUS:-1,2} still in use: $apps (stop that server first; production NOT restored)" | tee -a "$O/meta" >&2; RESTORE=0; exit 1; }
printf 'services:\n  %s:\n    environment:\n      DSV41_LMCACHE_DIR: /root/.cache/%s\n' "$VS" "$LMC" > "$VO"
stamp boot_start
docker compose -p "$VP" --project-directory "$VPD" -f "$VC" -f "$VO" $VX up -d >> "$O/meta" 2>&1 || exit 1
harness_bg vram_sampler "$O/vram"; vs=$HARNESS_BG_PID   # lib.sh: without the lock descriptor; finish kills it
up=0
for _ in $(seq 1 360); do
    ww_curl -sf -m 5 "$BASE/v1/models" >/dev/null && { up=1; break; }
    alive || break
    sleep 5
done
[ $up = 1 ] || { stamp boot_failed; exit 1; }
stamp serving
docker exec $VS env | grep -E '^CUDA_|^DSV41_|^EXL3_|^DS41_|^VLLM_' | grep -v -i key | sort > "$O/env"
prom boot
python3 - "$CTK" > "$O/warmup-body.json" <<'EOF'
import json, sys
print(json.dumps({"model": "DeepSeek V4.1 Flash", "max_tokens": 256, "temperature": 0,
                  "chat_template_kwargs": json.loads(sys.argv[1]),
                  "tools": [{"type": "function", "function": {"name": "write_file", "description": "Write a file",
                             "parameters": {"type": "object", "properties": {"path": {"type": "string"},
                             "content": {"type": "string"}}, "required": ["path", "content"]}}}],
                  "messages": [{"role": "user", "content": "Write a Python function that reverses a string to rev.py."}]}))
EOF
ww_curl -s -m 900 -H 'Content-Type: application/json' "$BASE/v1/chat/completions" \
    -d @"$O/warmup-body.json" > "$O/warmup.json"; stamp warmup
prom warm
while IFS='|' read -r name args; do
    [ -n "$name" ] || continue
    alive || { stamp "server_gone_before_$name"; exit 1; }
    stamp "arm_${name}_start"; prom "$name-before"
    measure_begin "vllm:$name"   # lib.sh: timed window (tools/ww_build.sh freezes builds)
    if [ "${args:0:1}" = "!" ]; then
        # "name|!command": a shell command against the running server (BASE, API_KEY, AUTH_HDR and O exported;
        # ww_curl for HTTP), e.g. the drafter-diff replay (plans/drafter-diff-probe.md)
        BASE=$BASE API_KEY=$API_KEY AUTH_HDR=$AUTH_HDR O=$O timeout 3000 bash -c "${args:1}" > "$O/$name.out" 2> "$O/$name.err"
    elif [ "$name" = edits6 ]; then
        # shellcheck disable=SC2086
        timeout 1800 python3 "$REPO_T/edit_scaling.py" --base "$BASE" --clients 6 --waves 1 --vary 0 > "$O/$name.jsonl" 2> "$O/$name.err"
    else
        # shellcheck disable=SC2086
        timeout 5400 env -C "$REPO_T" $UV app_build.py --base "$BASE" $args --chat-template-kwargs "$CTK" > "$O/$name.jsonl" 2> "$O/$name.err"
    fi
    echo "arm_${name}_rc=$? $(date -Is)" >> "$O/meta"
    measure_end
    prom "$name-after"
done <<< "$ARMS"
