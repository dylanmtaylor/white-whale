#!/bin/bash
# arm.sh <label> <kind> [ENV=VAL...]   (E0 on r68c + C1 404k native vs vLLM, 2026-12-05; from e3-e4-20261205/arm.sh)
# Main-checkout harness (production.env = r68c settings: arena v2 128 MiB, FREE_BATCH, LAZY_CAPACITY, WARMUP_DECODE),
# image ds4-flash-rs:tp2-r68c-20261205. Every boot adds DS4_STEP_TIMING=1 DS4_MOE_STATS=1, fresh prefix tier,
# GPU core dumps on (core-compose.yml) except kind nsys (CUPTI disables cores). The arena stays ON (production).
# kind: nsys   cold six-client 404k coding prime, long_decode (6 clients, 6 rounds) with 6 s light captures
#              3 s into waves 2 and 4 (DS4_NVTX=1, DS4_MOE_STATS=0)
#       c1     prime; long_decode --clients 1 (2 rounds + warm-up); long_decode --clients 6 (2 rounds + warm-up,
#              untraced step timing); 25k C1 edit_scaling --clients 1 --waves 2 --vary 7. Label N2 runs C6 before C1
#              (N1's C1-first order restored client 1 in C6 wave 0 while clients 2-6 prefilled, a second output class)
#              (N1 started before the 2-sample budget and ran 6 rounds / 7 waves)
#       trace  DS4_ALLOC_TRACE=1: no prime (wave 0 re-prefills anyway), long_decode --clients 6 --rounds 1 (pool-miss call sites; slow, not timed)
REPO=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine
export DS4_BENCH_OUT=$REPO/benchmarks/results/agents/e0-r68c-c1-20261205
label=$1; kind=$2; shift 2
if [ "$kind" = nsys ]; then export DS4_EXTRA_COMPOSE="-f $DS4_BENCH_OUT/nsys-light.yml"
else export DS4_EXTRA_COMPOSE="-f $DS4_BENCH_OUT/core-compose.yml"; fi
export DS4_IMAGE=${DS4_IMAGE:-ds4-flash-rs:tp2-r68c-20261205}
H=$REPO/benchmarks/harness
case $kind in nsys) set -- DS4_NVTX=1 DS4_MOE_STATS=0 "$@";; trace) set -- DS4_ALLOC_TRACE=1 "$@";; esac
source $H/lib.sh
O=$DS4_BENCH_OUT; HIST=$REPO/benchmarks/results/agents/vllm-gap-coding-20261205/histories.json
NS=/opt/nsys/target-linux-x64/nsys
rm -f "$O/DONE-$label" "$O/FAULT-$label"
xb=$(xid_count)
{
echo "start $(date -Is) label=$label kind=$kind image=$DS4_IMAGE image_id=$(docker image inspect $DS4_IMAGE --format '{{.Id}}') revision=$(docker image inspect $DS4_IMAGE --format '{{index .Config.Labels "org.opencontainers.image.revision"}}') args=DS4_STEP_TIMING=1 DS4_MOE_STATS=1 $*"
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
env_check() { docker exec $SERVICE env | grep -E '^CUDA_|^DS4_' | sort > "$O/$label.env"; }
faulted() { docker logs $SERVICE 2>&1 | grep -qE 'error 700|terminating worker|illegal memory|Could not retire|Warp MMU|POISON CHECK FAILED|engine marked unavailable' || [ "$(xid_count)" != "$xb" ]; }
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
coding() { # coding <clients> <rounds> <suffix> <phase>
    uvpy long_decode.py --histories "$HIST" --clients $1 --output 768 --rounds $2 > "$O/$label$3.jsonl" 2> "$O/$label$3.err" || crc=$?
    echo "coding$3_rc=$crc $(date -Is)" >> "$O/$label.meta"; snap $4
}
vram_ts & vs=$!
rc=0; crc=0
echo "boot_start $(date -Is)" >> "$O/$label.meta"
if server_up DS4_STEP_TIMING=1 DS4_MOE_STATS=1 "$@"; then
    echo "serving $(date -Is)" >> "$O/$label.meta"
    env_check; metrics_poll & mp=$!
    case $kind in
    c1)
        prime
        if [ "$label" = N2 ]; then   # C6 first, as on vLLM (V1): all six prefill cold together in wave 0 (A1 class)
            [ $crc = 0 ] && ! faulted && coding 6 2 "" coding
            [ $crc = 0 ] && ! faulted && coding 1 2 -c1 c1
        else
            [ $crc = 0 ] && ! faulted && coding 1 2 -c1 c1
            [ $crc = 0 ] && ! faulted && coding 6 2 "" coding
        fi
        if [ $crc = 0 ] && ! faulted; then
            DS4_GPUS=1,2 SERVER=external CLIENTS=1 WAVES=2 VARY=7 env -u SHELLOPTS bash $H/decode.sh "$label-25k" > "$O/$label-25k.summary" 2>&1 || crc=$?
            echo "c1_25k_rc=$crc $(date -Is)" >> "$O/$label.meta"
        fi ;;
    trace)
        coding 6 1 "" coding ;;
    nsys)
        prime
        if [ $crc = 0 ]; then
            uvpy long_decode.py --histories "$HIST" --clients 6 --output 768 --rounds 6 > "$O/$label.jsonl" 2> "$O/$label.err" & p=$!
            wait_count "$O/$label.jsonl" '"wave": ' 2 && sleep 3 && cap $label-coding404k 6
            wait_count "$O/$label.jsonl" '"wave": ' 4 && sleep 3 && cap $label-coding404k-w4 6
            wait $p || crc=$?
            echo "coding_rc=$crc $(date -Is)" >> "$O/$label.meta"; snap coding
        fi ;;
    esac
    snap final
    kill $mp 2>/dev/null
    faulted && touch "$O/FAULT-$label"
    sleep 3
    docker logs -t $SERVICE > "$O/$label.server.log" 2>&1; server_down
else rc=1; echo "server_up failed" >> "$O/$label.meta"; docker logs -t $SERVICE > "$O/$label.server.log" 2>&1; server_down; fi
kill $vs 2>/dev/null
log="$O/$label.server.log"
ls -la "$O/prefix-scratch" > "$O/$label.prefixls" 2>&1
n=0; for f in "$O"/prefix-scratch/core.*; do [ -e "$f" ] || continue; cp -a "$f" "$O/$label.$(basename $f)"; n=$((n+1)); done
xa=$(xid_count)
journalctl -k -b --no-pager 2>/dev/null | grep -i xid | tail -n $((xa-xb)) > "$O/$label.xid"
oom=$(grep -c -i 'out of memory' "$log"); rec=$(grep -c 'MoE allocation OOM' "$log"); exh=$(grep -c 'recovery=exhausted' "$log")
scr=$(grep -c -E 'scratch recovery|scratch OOM' "$log")
err=$(grep -c -E 'error 700|terminating worker|illegal memory|Could not retire|LSE writes|Warp MMU|POISON CHECK FAILED|engine marked unavailable' "$log")
refused=$(grep -c 'decode arena v2: DS4_DECODE_ARENA=2 refused' "$log")
{ echo "cores_copied=$n"; echo "out_of_memory_lines=$oom moe_oom_retry_lines=$rec exhausted=$exh scratch_recovery_lines=$scr fatal_lines=$err arena2_refused=$refused client_rc=$crc"
  echo "xid_after=$xa"; echo "rc=$rc end $(date -Is)"; } >> "$O/$label.meta"
{ [ "$xa" != "$xb" ] || [ "$n" != 0 ] || [ "$err" != 0 ] || [ "$crc" != 0 ] || [ "$rc" != 0 ] || [ "$refused" != 0 ]; } && touch "$O/FAULT-$label"
gzip -f "$log"
echo $rc > "$O/DONE-$label"
