#!/bin/bash
# final.sh <label> <native|vllm>   (2026-12-09 final native-vs-vLLM comparison; from r82 arm.sh kind full + e0 vllm.sh)
# One FRESH boot of one engine, then the same client sequence against 127.0.0.1:8001 for both engines:
#   warm-up    one 64-token chat request (both engines; vLLM compiles kernels on first use, native has WARMUP_DECODE)
#   prime      six_streams.py --seed 26611502719397 --input 404000 --output 128 (six cold 404k coding prompts;
#              vLLM: --baseline, i.e. client timing only)
#   coding     long_decode.py C6 404k --rounds 2 (wave 0 = a second cold 6 x 404k prefill of the coding histories)
#   c1         long_decode.py C1 404k --rounds 2
#   final25k   decode.sh CLIENTS="6 1" WAVES=2 VARY=7 (25k coding edits, C6 then C1)
#   nhash      needle_hash.py --seed 3901 --words 32000 --depths 0.3,0.95 (100k needles: r68c output class on native)
#   prompts    cold_prefill.py --timing-only: warm-up 5000,602047; set a 19000,602041 62000,602042 160000,602043 (cold);
#              set a again (exact repeat, warm; native --expect-cache-hit); set b 19000,5817 62000,5818 160000,5819 (cold)
#   short      decode.sh CLIENTS="1 4 6" WAVES=7 VARY=7 (Dec 4 short decode: first wave warm-up)
#   essay      long_ctx.sh WORDS=127000 WAVES=2 twice (-400k, -400k2; same seed, the second pass hits the prefix caches)
#   needles    needle_hash.py --seed 4102 --words 127000 (5 depths, ~401k tokens each, 400 tokens): retrieval gate
# Native: harness server_up (production.env of the main checkout + DS4_MOE_STATS=0 DS4_STEP_TIMING=1 (host clock only),
#   fresh prefix tier, GPU core dumps, hang watchdog). vLLM: ~/llm/models/dsv41-flash-exl3.yml (model-cli's generated
#   production file) + a fresh, empty LMCache disk dir for this run only (deleted after the run).
# Clients for vLLM add --external (long_decode), --baseline (six_streams), --no-metrics (cold_prefill).
REPO=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine
O=$REPO/benchmarks/results/agents/final-vllm-20261209
export DS4_BENCH_OUT=$O
export DS4_IMAGE=ds4-flash-rs:tp2-r82-20261208
label=$1; engine=$2
H=$REPO/benchmarks/harness
export DS4_EXTRA_COMPOSE="-f $O/core-compose.yml"
source $H/lib.sh
HIST=$REPO/benchmarks/results/agents/vllm-gap-coding-20261205/histories.json
VC=$HOME/llm/models/dsv41-flash-exl3.yml
VO=$O/vllm-lmcache-$label.yml
LMC=lmcache-final-$label
rm -f "$O/DONE-$label" "$O/FAULT-$label" "$O/HANG-$label"
[ $engine = vllm ] && [ -e $HOME/.cache/dsv41-flash-exl3/$LMC ] && { echo "lmcache dir $LMC exists: refusing" >&2; echo 2 > "$O/DONE-$label"; exit 2; }
load_key
UV="env -C $REPO/tools uv run -q --with tokenizers==0.22.2 python"
stamp() { echo "$1 $(date -Is)" >> "$O/$label.meta"; }
if [ $engine = vllm ]; then EXT=--external; BASE=--baseline; NM=--no-metrics; WARMX=; else EXT=; BASE=; NM=; WARMX=--expect-cache-hit; fi
snap() {
    if [ $engine = native ]; then
        curl -s -m 20 -H "Authorization: Bearer $API_KEY" http://127.0.0.1:8001/metrics > "$O/$label.metrics-$1.json"
    else
        curl -s -m 20 -H "Authorization: Bearer $API_KEY" http://127.0.0.1:8001/metrics | grep -E '^vllm:' | grep -v '_created' > "$O/$label.prom-$1.txt"
    fi
    stamp "phase_$1"
}
ambient() {
    nvidia-smi --query-gpu=timestamp,index,name,power.limit,power.draw,clocks.sm,clocks.mem,clocks.max.sm,temperature.gpu,memory.used,utilization.gpu,clocks_event_reasons.active --format=csv -i 1,2
    nvidia-smi -q -d CLOCK -i 1,2 | grep -A3 -E 'Applications Clocks|Locked|Default Applications' | head -40
    echo "uptime: $(uptime)"; free -g | head -2
    docker ps --format '{{.Names}} {{.Image}} {{.Status}}'
    nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv
}
fatal_re='error 700|terminating worker|illegal memory|Could not retire|Warp MMU|POISON CHECK FAILED|engine marked unavailable'
[ $engine = vllm ] && fatal_re='illegal memory|EngineDeadError|CUDA error|Xid|RuntimeError: CUDA|NCCL error'
faulted() { [ -e "$O/HANG-$label" ] || docker logs $SERVICE 2>&1 | grep -qE "$fatal_re" || [ "$(xid_count)" != "$xb" ] || ! docker ps -q -f name=$SERVICE | grep -q .; }
run() { # run <name> <cmd...>: client step, rc recorded (a failing client does not stop the run; a fault does)
    local n=$1; shift; local r=0
    timeout 5400 "$@" || r=$?
    echo "${n}_rc=$r $(date -Is)" >> "$O/$label.meta"; [ $r = 0 ] || crc=$((crc + 1))
}
ok() { ! faulted; }
xb=$(xid_count)
{
echo "start $(date -Is) label=$label engine=$engine"
[ $engine = native ] && echo "image=$DS4_IMAGE image_id=$(docker image inspect $DS4_IMAGE --format '{{.Id}}') revision=$(docker image inspect $DS4_IMAGE --format '{{index .Config.Labels "org.opencontainers.image.revision"}}') args=DS4_MOE_STATS=0 DS4_STEP_TIMING=1 harness=$(git -C $REPO rev-parse --short HEAD)"
[ $engine = vllm ] && echo "image=dsv41-flash-1017-exl3-3bpw-sm120-lmcache image_id=$(docker image inspect dsv41-flash-1017-exl3-3bpw-sm120-lmcache --format '{{.Id}}') compose=$VC sha256=$(sha256sum $VC | cut -c1-16) lmcache_dir=/root/.cache/$LMC"
echo "xid_before=$xb"
} > "$O/$label.meta"
ambient > "$O/$label.ambient" 2>&1
nvidia-smi --query-gpu=timestamp,index,power.draw,clocks.sm,clocks.mem,temperature.gpu,memory.used,utilization.gpu --format=csv,noheader -i 1,2 -l 5 > "$O/$label.smi.csv" 2>&1 & smi=$!
vram_sampler "$O/$label.vram" & vs=$!
rc=0; crc=0; wd=
stamp boot_start
# ---- boot ----
if [ $engine = native ]; then
    if server_up DS4_MOE_STATS=0 DS4_STEP_TIMING=1; then up=1; else up=0; fi
    [ $up = 1 ] && { docker exec $SERVICE env | grep -E '^CUDA_|^DS4_' | sort > "$O/$label.env"; env -u SHELLOPTS bash $O/watchdog.sh "$O" "$label" & wd=$!; }
else
    { docker stop -t 240 dsv41-flash-rust; docker rm dsv41-flash-rust; } >/dev/null 2>&1
    server_down
    printf 'services:\n  dsv41-flash-exl3:\n    environment:\n      DSV41_LMCACHE_DIR: /root/.cache/%s\n' "$LMC" > "$VO"
    docker compose -f $VC -f $VO up -d >> "$O/$label.meta" 2>&1 || rc=1
    up=0
    for i in $(seq 1 360); do
        curl -sf -m 5 -H "Authorization: Bearer $API_KEY" http://127.0.0.1:8001/v1/models >/dev/null && { up=1; break; }
        docker ps -q -f name=$SERVICE | grep -q . || break
        sleep 5
    done
    [ $up = 1 ] && docker exec $SERVICE env | grep -E '^CUDA_|^DSV41_|^EXL3_|^DS41_|^VLLM_' | sort > "$O/$label.env"
fi
stamp serving
echo "vram_after_boot $(nvidia-smi --query-gpu=index,memory.free,memory.used --format=csv,noheader,nounits -i 1,2 | tr '\n' ' ')" >> "$O/$label.meta"
if [ $up = 1 ] && [ $rc = 0 ]; then
    snap boot
    curl -s -m 900 -H "Authorization: Bearer $API_KEY" -H 'Content-Type: application/json' http://127.0.0.1:8001/v1/chat/completions \
        -d '{"model":"DeepSeek V4.1 Flash","max_tokens":64,"temperature":0,"messages":[{"role":"user","content":"Write a Python function that reverses a string."}]}' \
        > "$O/$label.warmup.json"; stamp warmup
    t=$(date +%s.%N)
    run prime $UV six_streams.py $BASE --seed 26611502719397 --input 404000 --output 128 --rounds 1 > "$O/$label.prime.jsonl" 2> "$O/$label.prime.err"
    echo "prime_wall_s=$(echo "$(date +%s.%N) - $t" | bc)" >> "$O/$label.meta"; snap prime
    ok && { run coding $UV long_decode.py $EXT --histories "$HIST" --clients 6 --output 768 --rounds 2 > "$O/$label.jsonl" 2> "$O/$label.err"; snap coding; }
    ok && { run c1 $UV long_decode.py $EXT --histories "$HIST" --clients 1 --output 768 --rounds 2 > "$O/$label-c1.jsonl" 2> "$O/$label-c1.err"; snap c1; }
    ok && { run 25k env -u SHELLOPTS DS4_GPUS=1,2 SERVER=external CLIENTS="6 1" WAVES=2 VARY=7 bash $H/decode.sh "$label-c6-25k" > "$O/$label-c6-25k.summary" 2>&1; snap final25k; }
    ok && { run nhash python3 -I $O/needle_hash.py --seed 3901 --words 32000 --depths 0.3,0.95 > "$O/$label-nhash.jsonl" 2> "$O/$label-nhash.err"; snap nhash; }
    if ok; then
        run pwarm python3 $REPO/tools/cold_prefill.py $NM --timing-only 5000,602047 > "$O/$label.warm" 2>&1
        for set in a w b; do
            case $set in a) cs="19000,602041 62000,602042 160000,602043"; x=;; w) cs="19000,602041 62000,602042 160000,602043"; x=$WARMX;; b) cs="19000,5817 62000,5818 160000,5819"; x=;; esac
            for c in $cs; do ok && run prompt_${set}_${c%%,*} python3 $REPO/tools/cold_prefill.py $NM $x --timing-only $c >> "$O/$label-$set.jsonl" 2>> "$O/$label-$set.err"; done
            snap prompts-$set
        done
    fi
    ok && { run short env -u SHELLOPTS DS4_GPUS=1,2 SERVER=external CLIENTS="1 4 6" WAVES=7 VARY=7 bash $H/decode.sh "$label-short" > "$O/$label-short.summary" 2>&1; snap short; }
    for e in 400k 400k2; do
        ok && { run essay_$e env -u SHELLOPTS SERVER=external WORDS=127000 WAVES=2 bash $H/long_ctx.sh "$label-$e" > "$O/$label-$e.out" 2>&1; grep -q 'request_errors=0' "$O/$label-$e.out" || crc=$((crc + 1)); snap essay-$e; }
    done
    ok && { run needles python3 -I $O/needle_hash.py --seed 4102 --words 127000 > "$O/$label-needles.jsonl" 2> "$O/$label-needles.err"; snap needles; }
    snap final
else rc=1; echo "boot failed" >> "$O/$label.meta"; fi
[ -n "$wd" ] && kill $wd 2>/dev/null
faulted && touch "$O/FAULT-$label"
sleep 3
docker logs -t $SERVICE > "$O/$label.server.log" 2>&1
if [ $engine = native ]; then
    server_down
else
    docker cp $SERVICE:/root/.cache/lmcache-server.log "$O/$label.lmcache-server.log" >/dev/null 2>&1
    docker compose -f $VC -f $VO down --timeout 240 >> "$O/$label.meta" 2>&1
    du -sh $HOME/.cache/dsv41-flash-exl3/$LMC >> "$O/$label.meta" 2>&1
    docker run --rm -v $HOME/.cache/dsv41-flash-exl3:/c alpine:3 rm -rf /c/$LMC
    echo "lmcache_dir_removed=$([ -e $HOME/.cache/dsv41-flash-exl3/$LMC ] && echo no || echo yes) shm_files=$(ls /dev/shm | wc -l)" >> "$O/$label.meta"
fi
kill $vs $smi 2>/dev/null
# never commit the key: replace it in every text output of this run
for f in "$O/$label".* "$O/$label"-*; do [ -f "$f" ] && grep -qF "$API_KEY" "$f" 2>/dev/null && sed -i "s|$API_KEY|\$API_KEY|g" "$f"; done
log="$O/$label.server.log"
[ $engine = native ] && { ls -la "$O/prefix-scratch" > "$O/$label.prefixls" 2>&1; n=0; for f in "$O"/prefix-scratch/core.*; do [ -e "$f" ] || continue; cp -a "$f" "/tmp/final/cores/$label.$(basename $f)"; n=$((n+1)); done; echo "cores_copied=$n" >> "$O/$label.meta"; }
xa=$(xid_count)
journalctl -k -b --no-pager 2>/dev/null | grep -i xid | tail -n $((xa-xb)) > "$O/$label.xid"
echo "fatal_lines=$(grep -cE "$fatal_re" "$log") out_of_memory_lines=$(grep -ci 'out of memory' "$log") moe_oom_retry_lines=$(grep -c 'MoE allocation OOM' "$log") exhausted=$(grep -c 'recovery=exhausted' "$log") request_error_lines=$(grep -c 'request error id=' "$log") preempt_lines=$(grep -ci 'preempt' "$log") client_failures=$crc hang=$([ -e $O/HANG-$label ] && echo 1 || echo 0)" >> "$O/$label.meta"
{ echo "xid_after=$xa"; echo "rc=$rc end $(date -Is)"; } >> "$O/$label.meta"
[ "$xa" != "$xb" ] && touch "$O/FAULT-$label"
gzip -f "$log"
echo $rc > "$O/DONE-$label"
