#!/bin/bash
# arm.sh <label> <kind> [DS4_IMAGE=img] [ENV=VAL...]   (F1/F3 peer ring + meminfo cache, 2026-12-06; from f1-f3-20261206/arm.sh)
# Harness = /tmp/ds4-peer-buf (experiment/peer-output-buffers merged with main: its override.yml forwards DS4_PEER_OUTPUT_RING*/DS4_MEMINFO_CACHE*).
# Every boot: production.env (arena v2 on) + DS4_MOE_STATS=0 (DS4_MOE_STATS=1 vetoes the no-wait branch), plus the arm's ENV=VAL.
# kind life/abx: cold 404k coding prime, long_decode.py --rounds 2 (warm-up + 2 waves), 25k C6 WAVES=2.
# (The remaining lines describe the E3/E4 original.)
# WT picks the harness: arena = /tmp/ds4-arena-v2 (experiment/decode-arena-v2 merged with main: production.env = r68b,
# forwards DS4_DECODE_ARENA*), twohome = /tmp/ds4-two-home (experiment/two-home-threads merged with main, forwards
# DS4_HOMES_THREADS), main = the main checkout. Only that worktree's override.yml forwards the branch's flags.
# Every boot: production.env + DS4_STEP_TIMING=1 DS4_MOE_STATS=1 DS4_DECODE_ARENA=0 (overridable by the arm's ENV=VAL;
# =0 publishes decode_expert_fills), fresh prefix tier, GPU core dumps on (core-compose.yml) except kind nsys.
# kind: coding  cold six-client 404k coding prime, long_decode.py (6 clients, 768 tokens, 6 rounds + warm-up), 25k C6 (7 waves)
#       life    E3 lifetime: prime, long_decode.py --rounds 1 (warm-up + 1 wave), 25k C6 WAVES=2
#       ident   E4 identity: 25k decode.sh CLIENTS="1 6" WAVES=3 VARY=7 (single-client then six-client), then prime + coding --rounds 1
#       nsys    prime, coding decode with a 6 s light capture 3 s into wave 2 (no 25k)
#       essay   long_ctx.sh WORDS=127000 WAVES=3 SERVER=external (6 x 400k essays)
#       needle  cold 400k needles (tools/needles.py --seed 4102 --words 127000)
REPO=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine
export DS4_BENCH_OUT=$REPO/benchmarks/results/agents/f1-f3-20261206
label=$1; kind=$2; shift 2
WT=peer
if [ "$kind" = nsys ]; then export DS4_EXTRA_COMPOSE="-f $DS4_BENCH_OUT/nsys-light.yml"
else export DS4_EXTRA_COMPOSE="-f $DS4_BENCH_OUT/core-compose.yml"; fi
export DS4_IMAGE=${DS4_IMAGE:-ds4-flash-rs:peer-ring-20261206}
args=(); for a in "$@"; do case $a in DS4_IMAGE=*) export DS4_IMAGE=${a#DS4_IMAGE=};; WT=*) WT=${a#WT=};; *) args+=("$a");; esac; done; set -- "${args[@]}"
# two-home arms: a 25k client content-check failure (the edit omits the requested function; serial and threaded two-home
# alike, IT2/IT2T) is recorded as c6_rc, not a fault
HOMES2=0; case " $* " in *" DS4_HOMES=2 "*) HOMES2=1;; esac
case $WT in peer) WTD=/tmp/ds4-peer-buf;; *) WTD=$REPO;; esac
H=$WTD/benchmarks/harness
case $kind in nsys) set -- DS4_NVTX=1 DS4_MOE_STATS=0 "$@";; esac
source $H/lib.sh
O=$DS4_BENCH_OUT; HIST=$REPO/benchmarks/results/agents/vllm-gap-coding-20261205/histories.json
NS=/opt/nsys/target-linux-x64/nsys
rm -f "$O/DONE-$label" "$O/FAULT-$label"
xb=$(xid_count)
{
echo "start $(date -Is) label=$label kind=$kind wt=$WTD image=$DS4_IMAGE image_id=$(docker image inspect $DS4_IMAGE --format '{{.Id}}') revision=$(docker image inspect $DS4_IMAGE --format '{{index .Config.Labels "org.opencontainers.image.revision"}}') args=DS4_MOE_STATS=0 $*"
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
coding() { # coding <rounds>
    uvpy long_decode.py --histories "$HIST" --clients 6 --output 768 --rounds $1 > "$O/$label.jsonl" 2> "$O/$label.err" || crc=$?
    echo "coding_rc=$crc $(date -Is)" >> "$O/$label.meta"; snap coding
}
c6() { # c6 <waves>
    local r=0
    DS4_GPUS=1,2 SERVER=external CLIENTS=6 WAVES=$1 VARY=7 env -u SHELLOPTS bash $H/decode.sh "$label-c6-25k" > "$O/$label-c6-25k.summary" 2>&1 || r=$?
    [ $r != 0 ] && [ $HOMES2 = 0 ] && crc=$r
    echo "c6_rc=$r $(date -Is)" >> "$O/$label.meta"
}
vram_ts & vs=$!
rc=0; crc=0
echo "boot_start $(date -Is)" >> "$O/$label.meta"
if server_up DS4_MOE_STATS=0 "$@"; then
    echo "serving $(date -Is)" >> "$O/$label.meta"
    env_check; metrics_poll & mp=$!
    case $kind in
    coding)
        prime
        [ $crc = 0 ] && ! faulted && coding 6
        [ $crc = 0 ] && ! faulted && c6 7 ;;
    life|abx)
        prime
        [ $crc = 0 ] && ! faulted && coding 2
        [ $crc = 0 ] && ! faulted && c6 2 ;;
    ident)
        DS4_GPUS=1,2 SERVER=external CLIENTS="1 6" WAVES=3 VARY=7 env -u SHELLOPTS bash $H/decode.sh "$label-id25k" > "$O/$label-id25k.summary" 2>&1 || crc=$?
        echo "id25k_rc=$crc $(date -Is)" >> "$O/$label.meta"; snap id25k
        [ $crc = 0 ] && ! faulted && prime
        [ $crc = 0 ] && ! faulted && coding 1 ;;
    nsys)
        prime
        if [ $crc = 0 ]; then
            uvpy long_decode.py --histories "$HIST" --clients 6 --output 768 --rounds 6 > "$O/$label.jsonl" 2> "$O/$label.err" & p=$!
            wait_count "$O/$label.jsonl" '"wave": ' 2 && sleep 3 && cap $label-coding404k 6
            wait $p || crc=$?
            echo "coding_rc=$crc $(date -Is)" >> "$O/$label.meta"; snap coding
        fi ;;
    essay)
        SERVER=external WORDS=127000 WAVES=3 env -u SHELLOPTS bash $H/long_ctx.sh "$label-400k" > "$O/$label-400k.out" 2>&1 || crc=$?
        grep -q 'request_errors=0' "$O/$label-400k.out" || crc=${crc/#0/9}
        echo "essay_rc=$crc $(date -Is)" >> "$O/$label.meta" ;;
    needle)
        python3 $REPO/tools/needles.py --seed 4102 --words 127000 > "$O/$label-needles-400k.jsonl" 2>&1 || crc=$?
        echo "needles_400k $(grep summary "$O/$label-needles-400k.jsonl") $(date -Is)" >> "$O/$label.meta" ;;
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
err=$(grep -c -E 'error 700|terminating worker|illegal memory|Could not retire|LSE writes|Warp MMU|POISON CHECK FAILED|engine marked unavailable|held by the other two-home thread|two-home helper thread exited' "$log")
# the warm-up concurrent-decode OOM is pre-existing on the two-home path (serial IT2 and threaded IT2T alike): recorded, not fatal
wuf=$(grep -c "warm-up concurrent decode failed" "$log")  # recorded, not fatal: serial two-home (IT2) fails the same way
refused=$(grep -c 'decode arena v2: DS4_DECODE_ARENA=2 refused' "$log")
echo "moe_path_line=$(grep -m1 -o 'decode MoE path: .*' "$log")" >> "$O/$label.meta"
echo "ring_lines=$(grep -o 'peer output ring: .*' "$log" | sort | uniq -c | tr '\n' ';')" >> "$O/$label.meta"
echo "meminfo_lines=$(grep -o 'meminfo cache: .*' "$log" | sort | uniq -c | tr '\n' ';')" >> "$O/$label.meta"
echo "arena_lines=$(grep -o 'decode arena v2: [a-z]*[^,]*' "$log" | sort | uniq -c | tr '\n' ';')" >> "$O/$label.meta"
{ echo "cores_copied=$n"; echo "out_of_memory_lines=$oom moe_oom_retry_lines=$rec exhausted=$exh scratch_recovery_lines=$scr fatal_lines=$err warmup_concurrent_failed=$wuf arena2_refused=$refused client_rc=$crc"
  echo "xid_after=$xa"; echo "rc=$rc end $(date -Is)"; } >> "$O/$label.meta"
{ [ "$xa" != "$xb" ] || [ "$n" != 0 ] || [ "$err" != 0 ] || [ "$crc" != 0 ] || [ "$rc" != 0 ]; } && touch "$O/FAULT-$label"
gzip -f "$log"
echo $rc > "$O/DONE-$label"
