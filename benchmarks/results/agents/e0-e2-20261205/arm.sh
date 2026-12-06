#!/bin/bash
# arm.sh <label> <kind> [DS4_IMAGE=img] [ENV=VAL...]   (E0-E2, 2026-12-05; from candidate-r68-flags-20261205/arm.sh)
# Main-checkout harness (benchmarks/harness, production.env = Round 68b: LAZY_CAPACITY, FREE_BATCH, WARMUP_DECODE).
# Every boot (from C2 on): production.env + DS4_STEP_TIMING=1 DS4_MOE_STATS=1 DS4_DECODE_ARENA=0 (arena off as in production;
# set only so /metrics reports decode_expert_fills; NS, C1 and N1 ran without it) + the arm's ENV=VAL, fresh prefix tier,
# GPU core dumps on (core-compose.yml) except kind nsys (CUPTI disables cores; nsys-light.yml instead).
# session.sh restores production at the end.
# kind: coding  cold six-client 404k coding prime (six_streams.py seed 26611502719397), long_decode.py on the
#               vllm-gap histories (6 clients, 768 tokens, 6 rounds + warm-up), then 25k C6 (edit_scaling.py
#               --clients 6 --waves 7 --vary 7 via decode.sh SERVER=external); /metrics after each phase
#       nsys    E0: DS4_NVTX=1, prime, coding decode with 6 s light captures 3 s into waves 2 and 4 (no 25k)
#       stats   E2: DS4_EXPERT_STATS=/prefix/expert-stats.json, prime + coding decode, then wait 65 s and one tiny
#               request to trigger the final dump; copied to <label>.expert-stats.json
#       essay   long_ctx.sh WORDS=127000 WAVES=3 SERVER=external (6 x 400k essays)
REPO=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine
H=$REPO/benchmarks/harness
export DS4_BENCH_OUT=$REPO/benchmarks/results/agents/e0-e2-20261205
label=$1; kind=$2; shift 2
if [ "$kind" = nsys ]; then export DS4_EXTRA_COMPOSE="-f $DS4_BENCH_OUT/nsys-light.yml"
else export DS4_EXTRA_COMPOSE="-f $DS4_BENCH_OUT/core-compose.yml"; fi
export DS4_IMAGE=${DS4_IMAGE:-ds4-flash-rs:tp2-r68b-20261205}
args=(); for a in "$@"; do case $a in DS4_IMAGE=*) export DS4_IMAGE=${a#DS4_IMAGE=};; *) args+=("$a");; esac; done; set -- "${args[@]}"
case $kind in nsys) set -- DS4_NVTX=1 DS4_MOE_STATS=0 "$@";; stats) set -- DS4_EXPERT_STATS=/prefix/expert-stats.json "$@";; esac
source $H/lib.sh
O=$DS4_BENCH_OUT; HIST=$REPO/benchmarks/results/agents/vllm-gap-coding-20261205/histories.json
NS=/opt/nsys/target-linux-x64/nsys
rm -f "$O/DONE-$label" "$O/FAULT-$label"
xb=$(xid_count)
{
echo "start $(date -Is) label=$label kind=$kind image=$DS4_IMAGE image_id=$(docker image inspect $DS4_IMAGE --format '{{.Id}}') revision=$(docker image inspect $DS4_IMAGE --format '{{index .Config.Labels "org.opencontainers.image.revision"}}') args=DS4_STEP_TIMING=1 DS4_MOE_STATS=1 DS4_DECODE_ARENA=0 $*"
echo "xid_before=$xb"
nvidia-smi --query-gpu=index,power.limit --format=csv,noheader
nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader -i 1,2
} > "$O/$label.meta"
load_key
uvpy() { (cd $REPO/tools && uv run -q --with tokenizers==0.22.2 python "$@"); }
snap() { curl -s -m 10 -H "Authorization: Bearer $API_KEY" http://127.0.0.1:8001/metrics > "$O/$label.metrics-$1.json"; echo "phase_$1 $(date -Is)" >> "$O/$label.meta"; }
metrics_poll() {
    while true; do
        r=$(curl -s -m 10 -H "Authorization: Bearer $API_KEY" http://127.0.0.1:8001/metrics) && [ -n "$r" ] && echo "{\"t\":\"$(date +%T)\",\"m\":$r}"
        sleep 30
    done >> "$O/$label.metrics.jsonl"
}
vram_ts() { while true; do echo "$(date +%T) $(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits -i 1,2 | tr '\n' ' ')"; sleep 2; done > "$O/$label.vram"; }
env_check() { docker exec dsv41-flash-exl3 env | grep -E '^CUDA_|^DS4_(DECODE_ARENA|RESIDENT_NOWAIT|POOL_CLASSES|COLD_PLAN|EXPERT_STATS|NVTX|WARMUP|FREE_BATCH|LAZY_CAPACITY|STEP_TIMING|MOE_STATS|HOT_PIN|FREE_ALL|HEAD_PARALLEL|MOE_HEADROOM)' | sort > "$O/$label.env"; }
faulted() { docker logs dsv41-flash-exl3 2>&1 | grep -qE 'error 700|terminating worker|illegal memory|Could not retire|Warp MMU' || [ "$(xid_count)" != "$xb" ]; }
wait_count() { # wait_count <file> <pattern> <n>
    until [ "$(grep -c "$2" "$1" 2>/dev/null)" -ge "$3" ]; do
        docker ps -q -f name=$SERVICE | grep -q . || return 1
        sleep 0.2
    done
}
cap() { # cap <name> <seconds>
    echo "nsys_start $1 $(date -Is)" >> "$O/$label.meta"
    docker exec $SERVICE $NS start --session=ds4 --sample=none -o /out/$1 --force-overwrite=true >> "$O/$label.nsys.log" 2>&1
    sleep $2
    docker exec $SERVICE $NS stop --session=ds4 >> "$O/$label.nsys.log" 2>&1
    echo "nsys_stop $1 $(date -Is)" >> "$O/$label.meta"
}
prime() {
    local t=$(date +%s.%N)
    uvpy six_streams.py --seed 26611502719397 --input 404000 --output 128 --rounds 1 \
        > "$O/$label.prime.jsonl" 2> "$O/$label.prime.err" || crc=$?
    echo "prime_wall_s=$(echo "$(date +%s.%N) - $t" | bc) prime_rc=$crc $(date -Is)" >> "$O/$label.meta"; snap prime
}
vram_ts & vs=$!
rc=0; crc=0
echo "boot_start $(date -Is)" >> "$O/$label.meta"
if server_up DS4_STEP_TIMING=1 DS4_MOE_STATS=1 DS4_DECODE_ARENA=0 "$@"; then
    echo "serving $(date -Is)" >> "$O/$label.meta"
    env_check; metrics_poll & mp=$!
    case $kind in
    coding|stats)
        prime
        if [ $crc = 0 ] && ! faulted; then
            uvpy long_decode.py --histories "$HIST" --clients 6 --output 768 --rounds 6 > "$O/$label.jsonl" 2> "$O/$label.err" || crc=$?
            echo "coding_rc=$crc $(date -Is)" >> "$O/$label.meta"; snap coding
        fi
        if [ $kind = coding ] && [ $crc = 0 ] && ! faulted; then
            DS4_GPUS=1,2 SERVER=external CLIENTS=6 WAVES=7 VARY=7 env -u SHELLOPTS bash $H/decode.sh "$label-c6-25k" > "$O/$label-c6-25k.summary" 2>&1 || crc=$?
            echo "c6_rc=$crc $(date -Is)" >> "$O/$label.meta"
        fi
        if [ $kind = stats ] && [ $crc = 0 ]; then
            sleep 65
            curl -s -m 120 -H "Authorization: Bearer $API_KEY" -H 'Content-Type: application/json' http://127.0.0.1:8001/v1/chat/completions \
                -d '{"model":"DeepSeek V4.1 Flash","messages":[{"role":"user","content":"Say ok."}],"max_tokens":8}' > "$O/$label.tiny.json" 2>&1
            sleep 5
            cp "$O/prefix-scratch/expert-stats.json" "$O/$label.expert-stats.json" && echo "stats_copied $(date -Is)" >> "$O/$label.meta"
        fi ;;
    nsys)
        prime
        if [ $crc = 0 ]; then
            uvpy long_decode.py --histories "$HIST" --clients 6 --output 768 --rounds 6 > "$O/$label.jsonl" 2> "$O/$label.err" & p=$!
            wait_count "$O/$label.jsonl" '"wave": ' 2 && sleep 3 && cap $label-coding404k 6
            wait_count "$O/$label.jsonl" '"wave": ' 4 && sleep 3 && cap $label-coding404k-w4 6
            wait $p || crc=$?
            echo "coding_rc=$crc $(date -Is)" >> "$O/$label.meta"; snap coding
        fi ;;
    essay)
        SERVER=external WORDS=127000 WAVES=3 env -u SHELLOPTS bash $H/long_ctx.sh "$label-400k" > "$O/$label-400k.out" 2>&1 || crc=$?
        grep -q 'request_errors=0' "$O/$label-400k.out" || crc=${crc/#0/9}
        echo "essay_rc=$crc $(date -Is)" >> "$O/$label.meta" ;;
    esac
    snap final
    kill $mp 2>/dev/null
    faulted && touch "$O/FAULT-$label"
    sleep 3
    docker logs -t dsv41-flash-exl3 > "$O/$label.server.log" 2>&1; server_down
else rc=1; echo "server_up failed" >> "$O/$label.meta"; docker logs -t dsv41-flash-exl3 > "$O/$label.server.log" 2>&1; server_down; fi
kill $vs 2>/dev/null
log="$O/$label.server.log"
ls -la "$O/prefix-scratch" > "$O/$label.prefixls" 2>&1
n=0; for f in "$O"/prefix-scratch/core.*; do [ -e "$f" ] || continue; cp -a "$f" "$O/$label.$(basename $f)"; n=$((n+1)); done
xa=$(xid_count)
journalctl -k -b --no-pager 2>/dev/null | grep -i xid | tail -n $((xa-xb)) > "$O/$label.xid"
oom=$(grep -c -i 'out of memory' "$log"); rec=$(grep -c 'MoE allocation OOM' "$log"); exh=$(grep -c 'recovery=exhausted' "$log")
scr=$(grep -c -E 'scratch recovery|scratch OOM' "$log")
err=$(grep -c -E 'error 700|terminating worker|illegal memory|Could not retire|LSE writes|Warp MMU' "$log")
{ echo "cores_copied=$n"; echo "out_of_memory_lines=$oom moe_oom_retry_lines=$rec exhausted=$exh scratch_recovery_lines=$scr fatal_lines=$err client_rc=$crc"
  echo "xid_after=$xa"; echo "rc=$rc end $(date -Is)"; } >> "$O/$label.meta"
{ [ "$xa" != "$xb" ] || [ "$n" != 0 ] || [ "$err" != 0 ] || [ "$crc" != 0 ] || [ "$rc" != 0 ]; } && touch "$O/FAULT-$label"
gzip -f "$log"
echo $rc > "$O/DONE-$label"
