#!/bin/bash
# Session decode-matrix (2026-12-16): one run = one FRESH boot of one engine, then the decode matrix against
# 127.0.0.1:8001. Boot, page-cache handling, fault checks and teardown are session cmp-1214's final.sh
# (results/agents/session-cmp-1214-20261215/cmp/final.sh) unchanged; its fixtures are replaced by the matrix:
#   warm-up    one 64-token chat request (final.sh's)
#   per context 4k / 25k / 32k / 128k / 400k (tools/edit_scaling.py --functions 112 / 700 / 894 / 3360 / 10080 --distinct;
#              700 functions = the published 25.6k fixture size, with distinct modules):
#              benchmarks/harness/decode.sh SERVER=external CLIENTS="1 2 3 4 5 6" WAVES=3 VARY=7 MAX_TOKENS=1500
#              DISTINCT=1 PRIME=1: one untimed cold wave of the six prompts (the prime), then per client count one
#              warm-up wave and two measured waves (warm prefixes; the window starts at each client's first token)
#   host_state (page cache of the two Engram shards, pressure, free) at serving, after the shard read, after each
#   context.
# matrix.sh <label> <native|vllm>
# Native: harness server_up with production's own WW_* values (runs/native-flags.env, read from the running production
#   container before the session; key, setup names and build revision excluded) + final.sh's pins (production values
#   of the names the harness pins off; observability), fresh prefix tier, GPU core dumps, hang watchdog.
# vLLM: ~/src/deepseek-flash-v4.1-dual-rtx-6000/compose/docker-compose.yml unchanged + an override that only sets
#   DSV41_LMCACHE_DIR to a fresh per-run directory (deleted after the run).
REPO=/tmp/ww-dm
S=$REPO/benchmarks/results/agents/session-decode-matrix-20261216
O=$S/runs
export WW_BENCH_OUT=$O WW_SESSION_DIR=$O NO_RESTORE=1
export WW_IMAGE=${WW_IMAGE:?set WW_IMAGE}
NATIVE_FLAGS_FILE=${NATIVE_FLAGS_FILE:-$O/native-flags.env}
label=$1; engine=$2
H=$REPO/benchmarks/harness
export WW_EXTRA_COMPOSE="-f $S/core-compose.yml"
source $H/lib.sh
install_restore_trap   # nested under session.sh: takes its own engine and helpers down; session.sh restores
mapfile -t NATIVE_FLAGS < "$NATIVE_FLAGS_FILE"
PINS=(WW_PREFIX_TURN_STEPS=1 WW_IDLE_OWN_OUTPUT=1 WW_DEFAULT_MAX_TOKENS=65536 WW_MOE_STATS=0 WW_STEP_TIMING=1)
bgkill() { local p; for p in "$@"; do [ -n "$p" ] || continue; pkill -P "$p" 2>/dev/null; kill "$p" 2>/dev/null; done; }
VR=$HOME/src/deepseek-flash-v4.1-dual-rtx-6000
VPD=$VR/compose
VC=$VPD/docker-compose.yml
VO=$O/vllm-lmcache-$label.yml
VIMG=dsv41-flash-1214-exl3-3bpw-sm120-lmcache
VCACHE=$HOME/.cache/dsv41-flash-1214-exl3
LMC=lmcache-dm-$label
SHARDS=(/mnt/models/dsv41-flash-1214-exl3/model-00047-of-00048.safetensors /mnt/models/dsv41-flash-1214-exl3/model-00048-of-00048.safetensors)
CONTEXTS=${CONTEXTS:-"4k:112 25k:700 32k:894 128k:3360 400k:10080"}
vcompose() { docker compose --project-directory "$VPD" -f "$VC" -f "$VO" "$@"; }
host_state() { # host_state TAG: page-cache residency of the two Engram shards, IO / memory pressure, free (session V method)
    {
        echo "# host state during $label ($(date -Is)), $1"
        uptime; free -g
        echo "--- /proc/pressure/io"; cat /proc/pressure/io
        echo "--- /proc/pressure/memory"; cat /proc/pressure/memory
        echo "--- page-cache residency of the two Engram shards (fincore -b)"
        fincore -b "${SHARDS[@]}"
    } > "$O/host-state-$label-$1.txt" 2>&1
    echo "engram_resident_$1=$(fincore -b -n -o RES,SIZE "${SHARDS[@]}" 2>/dev/null | awk '{r+=$1; s+=$2} END {if (s) printf "%.1f%%", 100*r/s}')" >> "$O/$label.meta"
}
rm -f "$O/DONE-$label" "$O/FAULT-$label" "$O/HANG-$label"
[ $engine = vllm ] && [ -e $VCACHE/$LMC ] && { echo "lmcache dir $LMC exists: refusing" >&2; echo 2 > "$O/DONE-$label"; exit 2; }
load_key
auth_header_file
stamp() { echo "$1 $(date -Is) home_free=$(df --output=avail -BG /home | tail -1 | tr -d ' ')" >> "$O/$label.meta"; }
snap() {
    if [ $engine = native ]; then
        ww_curl -s -m 20 http://127.0.0.1:8001/metrics > "$O/$label.metrics-$1.json"
    else
        ww_curl -s -m 20 http://127.0.0.1:8001/metrics | grep -E '^vllm:' | grep -v '_created' > "$O/$label.prom-$1.txt"
    fi
    stamp "phase_$1"
}
ambient() {
    nvidia-smi --query-gpu=timestamp,index,name,power.limit,power.draw,clocks.sm,clocks.mem,clocks.max.sm,temperature.gpu,memory.used,utilization.gpu,clocks_event_reasons.active --format=csv -i 1,2
    echo "uptime: $(uptime)"; free -g | head -2; df -h /home | tail -1
    docker ps --format '{{.Names}} {{.Image}} {{.Status}}'
}
fatal_re=$FATAL_RE
[ $engine = vllm ] && fatal_re='illegal memory|EngineDeadError|CUDA error|Xid|RuntimeError: CUDA|NCCL error'
CNAME=$SERVICE; [ $engine = vllm ] && CNAME=dsv41-flash-exl3
faulted() { [ -e "$O/HANG-$label" ] || docker logs $CNAME 2>&1 | grep -qE "$fatal_re" || [ "$(xid_count)" != "$xb" ] || ! docker ps -q -f name="^$CNAME\$" | grep -q .; }
ok() { ! faulted; }
xb=$(xid_count)
{
echo "start $(date -Is) label=$label engine=$engine"
[ $engine = native ] && echo "image=$WW_IMAGE image_id=$(docker image inspect $WW_IMAGE --format '{{.Id}}') revision=$(docker image inspect $WW_IMAGE --format '{{index .Config.Labels "org.opencontainers.image.revision"}}') args=native-flags.env(${#NATIVE_FLAGS[@]} production flags) ${PINS[*]} harness=$(git -C $REPO rev-parse --short HEAD)"
[ $engine = native ] && echo "native_flags=$NATIVE_FLAGS_FILE sha256=$(sha256sum "$NATIVE_FLAGS_FILE" | cut -c1-16) cold_plan=$(grep '^WW_COLD_PLAN=' "$NATIVE_FLAGS_FILE")"
[ $engine = vllm ] && echo "image=$VIMG image_id=$(docker image inspect $VIMG --format '{{.Id}}') repo=$VR commit=$(git -C $VR rev-parse HEAD) dirty=$(git -C $VR status --porcelain | wc -l) compose=$VC sha256=$(sha256sum $VC | cut -c1-16) lmcache_dir=/root/.cache/$LMC"
echo "contexts=$CONTEXTS"
echo "xid_before=$xb"
} > "$O/$label.meta"
ambient > "$O/$label.ambient" 2>&1
harness_bg nvidia-smi --query-gpu=timestamp,index,power.draw,clocks.sm,clocks.mem,temperature.gpu,memory.used,utilization.gpu --format=csv,noheader -i 1,2 -l 5 > "$O/$label.smi.csv" 2>&1; smi=$HARNESS_BG_PID
rc=0; crc=0; wd=
stamp boot_start
# ---- boot ----
if [ $engine = native ]; then
    if server_up "${NATIVE_FLAGS[@]}" "${PINS[@]}"; then up=1; else up=0; fi
    if [ $up = 1 ]; then
        docker exec $SERVICE env | grep -E '^CUDA_|^WW_|^RAYON' | grep -vi key | sort > "$O/$label.env"
        LC_ALL=C diff <(grep -vE '^NVIDIA_VISIBLE' "$O/production-before.env" | LC_ALL=C sort) <(LC_ALL=C sort "$O/$label.env") > "$O/$label.envdiff"
        echo "env_unexpected_diff=$(grep -E '^[<>]' "$O/$label.envdiff" | grep -vE '^[<>] (WW_STEP_TIMING|WW_MOE_STATS|CUDA_COREDUMP_|CUDA_ENABLE_)' | tr '\n' ' ')" >> "$O/$label.meta"
        harness_bg env -u SHELLOPTS bash $H/hang/hang_watchdog.sh "$O" "$label"; wd=$HARNESS_BG_PID
    fi
else
    stop_production
    server_down
    printf 'services:\n  deepseek-v41-flash:\n    environment:\n      DSV41_LMCACHE_DIR: /root/.cache/%s\n' "$LMC" > "$VO"
    vcompose up -d >> "$O/$label.meta" 2>&1 || rc=1
    up=0
    for i in $(seq 1 360); do
        ww_curl -sf -m 5 http://127.0.0.1:8001/v1/models >/dev/null && { up=1; break; }
        docker ps -q -f name='^dsv41-flash-exl3$' | grep -q . || break
        sleep 5
    done
    [ $up = 1 ] && docker exec dsv41-flash-exl3 env | grep -E '^CUDA_|^DSV41_|^EXL3_|^DS41_|^VLLM_' | grep -vi key | sort > "$O/$label.env"
fi
stamp serving
host_state serving
if [ "${WARM_ENGRAM:-1}" = 1 ] && [ $up = 1 ]; then
    t=$(date +%s.%N); cat "${SHARDS[@]}" > /dev/null
    echo "engram_read_s=$(echo "$(date +%s.%N) - $t" | bc)" >> "$O/$label.meta"
    host_state warm
fi
echo "vram_after_boot $(nvidia-smi --query-gpu=index,memory.free,memory.used --format=csv,noheader,nounits -i 1,2 | tr '\n' ' ')" >> "$O/$label.meta"
if [ $up = 1 ] && [ $rc = 0 ]; then
    snap boot
    ww_curl -s -m 900 -H 'Content-Type: application/json' http://127.0.0.1:8001/v1/chat/completions \
        -d '{"model":"DeepSeek V4.1 Flash","max_tokens":64,"temperature":0,"messages":[{"role":"user","content":"Write a Python function that reverses a string."}]}' \
        > "$O/$label.warmup.json"; stamp warmup
    for cf in $CONTEXTS; do
        ctx=${cf%%:*}; nf=${cf#*:}
        ok || break
        stamp "ctx_${ctx}_start"
        # decode.sh marks the timed window itself (measure_begin after its untimed prime)
        timeout 3600 env -u SHELLOPTS WW_GPUS=1,2 SERVER=external CLIENTS="1 2 3 4 5 6" WAVES=3 VARY=7 MAX_TOKENS=1500 \
            DISTINCT=1 PRIME=1 FUNCTIONS=$nf bash $H/decode.sh "$label-$ctx" > "$O/$label-$ctx.summary" 2>&1; r=$?
        echo "ctx_${ctx}_rc=$r functions=$nf $(date -Is)" >> "$O/$label.meta"; [ $r = 0 ] || crc=$((crc + 1))
        for c in 1 2 3 4 5 6; do [ "$(grep -c '"shared_tok_s"' "$O/$label-$ctx-c$c.jsonl" 2>/dev/null)" = 3 ] || { crc=$((crc + 1)); echo "ctx_${ctx}_c${c}_incomplete" >> "$O/$label.meta"; }; done
        snap "ctx-$ctx"; host_state "ctx-$ctx"
    done
    snap final
    host_state final
else rc=1; echo "boot failed" >> "$O/$label.meta"; fi
bgkill "$wd"
faulted && touch "$O/FAULT-$label"
sleep 3
docker logs -t $CNAME > "$O/$label.server.log" 2>&1
if [ $engine = native ]; then
    ls -la "$O/prefix-scratch" > "$O/$label.prefixls" 2>&1; du -sh "$O/prefix-scratch" >> "$O/$label.meta" 2>&1
    server_down
else
    docker cp dsv41-flash-exl3:/root/.cache/lmcache-server.log "$O/$label.lmcache-server.log" >/dev/null 2>&1
    vcompose down --timeout 240 >> "$O/$label.meta" 2>&1
    du -sh $VCACHE/$LMC >> "$O/$label.meta" 2>&1
    docker run --rm -v $VCACHE:/c alpine:3 rm -rf /c/$LMC
    echo "lmcache_dir_removed=$([ -e $VCACHE/$LMC ] && echo no || echo yes) shm_files=$(ls /dev/shm | wc -l)" >> "$O/$label.meta"
fi
bgkill $smi
# never commit the key: replace it in every text output of this run
files=(); for f in "$O/$label".* "$O/$label"-*; do [ -f "$f" ] && files+=("$f"); done; scrub_key "${files[@]}"
log="$O/$label.server.log"
[ $engine = native ] && { n=0; mkdir -p "$O/cores"; for f in "$O"/prefix-scratch/core.*; do [ -e "$f" ] || continue; cp -a "$f" "$O/cores/$label.$(basename $f)"; n=$((n+1)); done; echo "cores_copied=$n" >> "$O/$label.meta"; docker run --rm -v "$O/prefix-scratch:/p" alpine:3 sh -c 'rm -rf /p/*' 2>/dev/null || rm -rf "$O"/prefix-scratch/*; }
xa=$(xid_count)
journalctl -k -b --no-pager 2>/dev/null | grep -i xid | tail -n $((xa-xb)) > "$O/$label.xid"
echo "fatal_lines=$(grep -cE "$fatal_re" "$log") out_of_memory_lines=$(grep -ci 'out of memory' "$log") moe_oom_retry_lines=$(grep -c 'MoE allocation OOM' "$log") exhausted=$(grep -c 'recovery=exhausted' "$log") request_error_lines=$(grep -c 'request error id=' "$log") preempt_lines=$(grep -ci 'preempt' "$log") client_failures=$crc hang=$([ -e $O/HANG-$label ] && echo 1 || echo 0)" >> "$O/$label.meta"
{ echo "xid_after=$xa"; echo "rc=$rc end $(date -Is) home_free=$(df --output=avail -BG /home | tail -1 | tr -d ' ')"; } >> "$O/$label.meta"
[ "$xa" != "$xb" ] && touch "$O/FAULT-$label"
gzip -f "$log"
echo $rc > "$O/DONE-$label"
exit $rc
