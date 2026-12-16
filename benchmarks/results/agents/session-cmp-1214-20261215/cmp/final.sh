#!/bin/bash
# 2026-12-15 session cmp-1214 (Part 2): copied from session V's final.sh (results/agents/final-vllm-20261214/final.sh) with
# the fixtures and measurement logic unchanged. Changes:
#   - the 1214 pack; native image from WW_IMAGE (the Part 1 final image), native flags from NATIVE_FLAGS_FILE (production's
#     own WW_* values read from the running production container before the session, WW_COLD_PLAN per the Part 1 decision);
#   - vLLM = ~/src/deepseek-flash-v4.1-dual-rtx-6000/compose/docker-compose.yml (the user's stack, unchanged) plus an
#     override that only sets DSV41_LMCACHE_DIR to a fresh per-run directory (deleted after the run);
#   - page cache: host_state snapshots (fincore of the two Engram shards, /proc/pressure, free) at serving, after the
#     shard read, after the prime and after the cold prompts; WARM_ENGRAM=1 (default) reads both shards once (cat to
#     /dev/null) after serving and before the warm-up request, for both engines alike;
#   - QUALITY=1: after the timed phases, GSM8K-200 + HumanEval-164 sandboxed with the vLLM repo's bench/run_quality.sh
#     (greedy, thinking off, as it specifies) and the harness needles (tools/needles.py 100k / 400k / 100k at 2,000
#     tokens), not timed.
# Session V's header follows.
# 2026-12-14 session V (final-vllm-20261214): copied from final-vllm-20261213/final.sh with the fixtures and measurement
# logic unchanged. Changes: image white-whale:4c1fe9e (= white-whale:latest, production); native boots pass production's
# own flags (native-flags.env, written by session.sh from the running production container, key and setup names
# excluded) before the pins below, and record the bench container's env difference to production ($label.envdiff);
# the key never goes on a command line (ww_curl with the harness header file, scrub_key); background helpers through
# harness_bg; client runs inside measure_begin / measure_end windows; the nested restore trap (session.sh restores);
# lib.sh's FATAL_RE for native; nvidia-smi compute apps without process names; no LiteLLM (lite) arms.
# final.sh <label> <native|vllm>   (2026-12-13 session V: native-vs-vLLM comparison on the final production configuration;
# from final-vllm-20261209/final.sh plus the agent-turn and planning phases of vllm_reference.sh / turn_ttft.py closed-loop)
# One FRESH boot of one engine, then the same client sequence against 127.0.0.1:8001 for both engines:
#   warm-up    one 64-token chat request
#   prime      six_streams.py --seed 26611502719397 --input 404000 --output 128 (vLLM: --baseline)
#   coding     long_decode.py C6 404k --rounds 2 (wave 0 = a second cold 6 x 404k prefill)
#   c1         long_decode.py C1 404k --rounds 2
#   final25k   decode.sh CLIENTS="6 1" WAVES=2 VARY=7 (25k coding edits; C6 wave 0 = six cold shared-prefix edits)
#   nhash      needle_hash.py --seed 3901 --words 32000 --depths 0.3,0.95
#   prompts    cold_prefill.py --timing-only: warm-up, set a cold, set a exact repeat, set b cold
#   short      decode.sh CLIENTS="1 4 6" WAVES=7 VARY=7
#   essay      long_ctx.sh WORDS=127000 WAVES=2 twice
#   needles    needle_hash.py --seed 4102 --words 127000
#   turn       agent-turn TTFT fixture: turn_ttft.py closed-loop's app_build.py arguments (--history 40000 --user-delay 2
#              --resend exact --clients 1, greedy), halves h1 (ud1) and h2 (ud2); with LITE=1 (native) also lu1 / lu2:
#              the same through LiteLLM's `DeepSeek V4.1 Flash Rust (deepseek)` route (history seed 20261213, so its
#              prompts are new to the engine)
#   planning   app_build.py arms as vllm_reference.sh: plan-t0, plan-t1-s1000, plan-t1-s20261210, code-t0,
#              code-t1-s20261210, plan-c3-t1-s1000
# Native: harness server_up (production.env + the production-only flags the harness pins off: WW_PREFIX_TURN_STEPS=1
#   WW_IDLE_OWN_OUTPUT=1 WW_DEFAULT_MAX_TOKENS=65536; observability WW_MOE_STATS=0 WW_STEP_TIMING=1), fresh prefix tier,
#   GPU core dumps, hang watchdog. vLLM: ~/llm/models/dsv41-flash-exl3.yml (project models) + a fresh LMCache disk dir.
REPO=/tmp/ww-cmp
O=$REPO/benchmarks/results/agents/session-cmp-1214-20261215/cmp
export WW_BENCH_OUT=$O WW_SESSION_DIR=$O NO_RESTORE=1
export WW_IMAGE=${WW_IMAGE:?set WW_IMAGE}
NATIVE_FLAGS_FILE=${NATIVE_FLAGS_FILE:-$O/native-flags.env}
label=$1; engine=$2
H=$REPO/benchmarks/harness
export WW_EXTRA_COMPOSE="-f $O/core-compose.yml"
source $H/lib.sh
install_restore_trap   # nested under session.sh: takes its own engine and helpers down; session.sh restores
mapfile -t NATIVE_FLAGS < "$NATIVE_FLAGS_FILE"
PINS=(WW_PREFIX_TURN_STEPS=1 WW_IDLE_OWN_OUTPUT=1 WW_DEFAULT_MAX_TOKENS=65536 WW_MOE_STATS=0 WW_STEP_TIMING=1)
bgkill() { local p; for p in "$@"; do [ -n "$p" ] || continue; pkill -P "$p" 2>/dev/null; kill "$p" 2>/dev/null; done; }
HIST=$REPO/benchmarks/results/agents/vllm-gap-coding-20261205/histories.json
VR=$HOME/src/deepseek-flash-v4.1-dual-rtx-6000
VPD=$VR/compose
VC=$VPD/docker-compose.yml
VO=$O/vllm-lmcache-$label.yml
VIMG=dsv41-flash-1214-exl3-3bpw-sm120-lmcache
VCACHE=$HOME/.cache/dsv41-flash-1214-exl3
LMC=lmcache-cmp-$label
SHARDS=(/mnt/models/dsv41-flash-1214-exl3/model-00047-of-00048.safetensors /mnt/models/dsv41-flash-1214-exl3/model-00048-of-00048.safetensors)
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
CTK='{"thinking": true, "reasoning_effort": "high"}'
H1=plan-configurator-state,plan-fastapi-review
H2=plan-rust-async,plan-dashboard-spec
rm -f "$O/DONE-$label" "$O/FAULT-$label" "$O/HANG-$label"
[ $engine = vllm ] && [ -e $VCACHE/$LMC ] && { echo "lmcache dir $LMC exists: refusing" >&2; echo 2 > "$O/DONE-$label"; exit 2; }
load_key
auth_header_file
UV="env -C $REPO/tools uv run -q --with tokenizers==0.22.2 python"
stamp() { echo "$1 $(date -Is) home_free=$(df --output=avail -BG /home | tail -1 | tr -d ' ')" >> "$O/$label.meta"; }
if [ $engine = vllm ]; then EXT=--external; BASE_=--baseline; NM=--no-metrics; WARMX=; APPX=(--chat-template-kwargs "$CTK")
else EXT=; BASE_=; NM=; WARMX=--expect-cache-hit; APPX=(--log-cmd "docker logs -t --since {since} $SERVICE"); fi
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
    nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv
}
fatal_re=$FATAL_RE
[ $engine = vllm ] && fatal_re='illegal memory|EngineDeadError|CUDA error|Xid|RuntimeError: CUDA|NCCL error'
CNAME=$SERVICE; [ $engine = vllm ] && CNAME=dsv41-flash-exl3
faulted() { [ -e "$O/HANG-$label" ] || docker logs $CNAME 2>&1 | grep -qE "$fatal_re" || [ "$(xid_count)" != "$xb" ] || ! docker ps -q -f name="^$CNAME\$" | grep -q .; }
run() { # run <name> <cmd...>: client step, rc recorded (a failing client does not stop the run; a fault does)
    local n=$1; shift; local r=0
    measure_begin "$label-$n"; timeout 5400 "$@" || r=$?; measure_end
    echo "${n}_rc=$r $(date -Is)" >> "$O/$label.meta"; [ $r = 0 ] || crc=$((crc + 1))
}
ok() { ! faulted; }
app() { # app <name> <app_build args...>
    local n=$1; shift
    ok || return 0
    snap "app-$n-before"
    run "app_$n" $UV app_build.py --base http://127.0.0.1:8001 "${APPX[@]}" "$@" > "$O/$label-app-$n.jsonl" 2> "$O/$label-app-$n.err"
    snap "app-$n-after"
}
xb=$(xid_count)
{
echo "start $(date -Is) label=$label engine=$engine"
[ $engine = native ] && echo "image=$WW_IMAGE image_id=$(docker image inspect $WW_IMAGE --format '{{.Id}}') revision=$(docker image inspect $WW_IMAGE --format '{{index .Config.Labels "org.opencontainers.image.revision"}}') args=native-flags.env(${#NATIVE_FLAGS[@]} production flags) ${PINS[*]} harness=$(git -C $REPO rev-parse --short HEAD)"
[ $engine = native ] && echo "native_flags=$NATIVE_FLAGS_FILE sha256=$(sha256sum "$NATIVE_FLAGS_FILE" | cut -c1-16) cold_plan=$(grep '^WW_COLD_PLAN=' "$NATIVE_FLAGS_FILE")"
[ $engine = vllm ] && echo "image=$VIMG image_id=$(docker image inspect $VIMG --format '{{.Id}}') repo=$VR commit=$(git -C $VR rev-parse HEAD) dirty=$(git -C $VR status --porcelain | wc -l) compose=$VC sha256=$(sha256sum $VC | cut -c1-16) lmcache_dir=/root/.cache/$LMC"
echo "xid_before=$xb"
} > "$O/$label.meta"
ambient > "$O/$label.ambient" 2>&1
harness_bg nvidia-smi --query-gpu=timestamp,index,power.draw,clocks.sm,clocks.mem,temperature.gpu,memory.used,utilization.gpu --format=csv,noheader -i 1,2 -l 5 > "$O/$label.smi.csv" 2>&1; smi=$HARNESS_BG_PID
harness_bg vram_sampler "$O/$label.vram"; vs=$HARNESS_BG_PID
rc=0; crc=0; wd=
stamp boot_start
# ---- boot ----
if [ $engine = native ]; then
    if server_up "${NATIVE_FLAGS[@]}" "${PINS[@]}"; then up=1; else up=0; fi
    if [ $up = 1 ]; then
        docker exec $SERVICE env | grep -E '^CUDA_|^WW_|^RAYON' | grep -vi key | sort > "$O/$label.env"
        # bench container vs production (production-before.env): expected only the observability pins and core dumps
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
    t=$(date +%s.%N)
    run prime $UV six_streams.py $BASE_ --seed 26611502719397 --input 404000 --output 128 --rounds 1 > "$O/$label.prime.jsonl" 2> "$O/$label.prime.err"
    echo "prime_wall_s=$(echo "$(date +%s.%N) - $t" | bc)" >> "$O/$label.meta"; snap prime; host_state prime
    ok && { run coding $UV long_decode.py $EXT --histories "$HIST" --clients 6 --output 768 --rounds 2 > "$O/$label.jsonl" 2> "$O/$label.err"; snap coding; }
    ok && { run c1 $UV long_decode.py $EXT --histories "$HIST" --clients 1 --output 768 --rounds 2 > "$O/$label-c1.jsonl" 2> "$O/$label-c1.err"; snap c1; }
    ok && { run 25k env -u SHELLOPTS WW_GPUS=1,2 SERVER=external CLIENTS="6 1" WAVES=2 VARY=7 bash $H/decode.sh "$label-c6-25k" > "$O/$label-c6-25k.summary" 2>&1; snap final25k; }
    ok && { run nhash python3 -I $O/needle_hash.py --seed 3901 --words 32000 --depths 0.3,0.95 > "$O/$label-nhash.jsonl" 2> "$O/$label-nhash.err"; snap nhash; }
    if ok; then
        run pwarm python3 $REPO/tools/cold_prefill.py $NM --timing-only 5000,602047 > "$O/$label.warm" 2>&1
        for set in a w b; do
            case $set in a) cs="19000,602041 62000,602042 160000,602043"; x=;; w) cs="19000,602041 62000,602042 160000,602043"; x=$WARMX;; b) cs="19000,5817 62000,5818 160000,5819"; x=;; esac
            for c in $cs; do ok && run prompt_${set}_${c%%,*} python3 $REPO/tools/cold_prefill.py $NM $x --timing-only $c >> "$O/$label-$set.jsonl" 2>> "$O/$label-$set.err"; done
            snap prompts-$set
        done
        host_state prompts
    fi
    ok && { run short env -u SHELLOPTS WW_GPUS=1,2 SERVER=external CLIENTS="1 4 6" WAVES=7 VARY=7 bash $H/decode.sh "$label-short" > "$O/$label-short.summary" 2>&1; snap short; }
    for e in 400k 400k2; do
        ok && { run essay_$e env -u SHELLOPTS SERVER=external WORDS=127000 WAVES=2 bash $H/long_ctx.sh "$label-$e" > "$O/$label-$e.out" 2>&1; grep -q 'request_errors=0' "$O/$label-$e.out" || crc=$((crc + 1)); snap essay-$e; }
    done
    ok && { run needles python3 -I $O/needle_hash.py --seed 4102 --words 127000 > "$O/$label-needles.jsonl" 2> "$O/$label-needles.err"; snap needles; }
    # ---- agent-turn TTFT (closed loop, greedy, 2 s user think time, exact re-send) ----
    app ud1 --tasks $H1 --history 40000 --user-delay 2 --resend exact --clients 1
    app ud2 --tasks $H2 --history 40000 --user-delay 2 --resend exact --clients 1
    # ---- planning and default (code) sets (vllm_reference.sh arms) ----
    app plan-t0 --tasks planning
    app plan-t1-s1000 --tasks planning --temperature 1 --seed-base 1000
    app plan-t1-s20261210 --tasks planning --temperature 1 --seed-base 20261210
    app code-t0 --tasks default
    app code-t1-s20261210 --tasks default --temperature 1 --seed-base 20261210
    app plan-c3-t1-s1000 --tasks planning --clients 3 --temperature 1 --seed-base 1000
    snap final
    host_state final
    if [ "${QUALITY:-0}" = 1 ] && ok; then   # not timed: correctness only
        stamp quality_start
        ( cd /tmp && PORT=8001 SERVED_MODEL="DeepSeek V4.1 Flash" OUT="$O/$label-quality-probe.jsonl" \
            timeout 7200 env -u SHELLOPTS bash "$VR/bench/run_quality.sh" ) > "$O/$label-quality.txt" 2>&1
        echo "quality_rc=$? $(grep -E 'GSM8K|HumanEval' "$O/$label-quality.txt" | tr '\n' ' ')" >> "$O/$label.meta"
        for nd in "100k:--seed 3901 --words 32000" "400k:--seed 4102 --words 127000" "100k-2k:--seed 3901 --words 32000 --max-tokens 2000"; do
            ok || break
            # shellcheck disable=SC2086
            timeout 3600 python3 "$REPO/tools/needles.py" --base http://127.0.0.1:8001 ${nd#*:} > "$O/$label-qneedles-${nd%%:*}.jsonl" 2>&1
            echo "qneedles_${nd%%:*}=$(grep summary "$O/$label-qneedles-${nd%%:*}.jsonl" | tr '\n' ' ')" >> "$O/$label.meta"
        done
        stamp quality_end
    fi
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
bgkill $vs $smi
# never commit the key: replace it in every text output of this run
files=(); for f in "$O/$label".* "$O/$label"-*; do [ -f "$f" ] && files+=("$f"); done; scrub_key "${files[@]}"
log="$O/$label.server.log"
[ $engine = native ] && { n=0; mkdir -p "$O/cores"; for f in "$O"/prefix-scratch/core.*; do [ -e "$f" ] || continue; cp -a "$f" "$O/cores/$label.$(basename $f)"; n=$((n+1)); done; echo "cores_copied=$n" >> "$O/$label.meta"; rm -rf "$O"/prefix-scratch/*; }
xa=$(xid_count)
journalctl -k -b --no-pager 2>/dev/null | grep -i xid | tail -n $((xa-xb)) > "$O/$label.xid"
echo "fatal_lines=$(grep -cE "$fatal_re" "$log") out_of_memory_lines=$(grep -ci 'out of memory' "$log") moe_oom_retry_lines=$(grep -c 'MoE allocation OOM' "$log") exhausted=$(grep -c 'recovery=exhausted' "$log") request_error_lines=$(grep -c 'request error id=' "$log") preempt_lines=$(grep -ci 'preempt' "$log") client_failures=$crc hang=$([ -e $O/HANG-$label ] && echo 1 || echo 0)" >> "$O/$label.meta"
{ echo "xid_after=$xa"; echo "rc=$rc end $(date -Is) home_free=$(df --output=avail -BG /home | tail -1 | tr -d ' ')"; } >> "$O/$label.meta"
[ "$xa" != "$xb" ] && touch "$O/FAULT-$label"
gzip -f "$log"
echo $rc > "$O/DONE-$label"
exit $rc
