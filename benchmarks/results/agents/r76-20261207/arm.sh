#!/bin/bash
# arm.sh <label> <kind> WT=<worktree> DS4_IMAGE=img [ENV=VAL...]   (R3-2/R3-4 kernel levers, 2026-12-06; from R3-1 arm.sh)
# r76 (from r75): nsys captures -> /tmp/r76/nsys (nsys-light.yml), GPU cores -> /tmp/r76/cores. At serving: boot lines
# (confidence policy / dense context / cuBLAS / arena / select-batch announcements) -> <label>.bootlines, free VRAM after
# boot -> meta vram_after_boot, and a /metrics snapshot (metrics-boot.json: meminfo counters after the warm-up).
# R3-2: WT=/tmp/ds4-owner-kernels DS4_IMAGE=ds4-flash-rs:verify-tiles-20261206, arms vary DS4_VERIFY_MX_TILES_UPTO.
# R3-4: WT=/tmp/ds4-multirow-scorer DS4_IMAGE=ds4-flash-rs:multirow-scorer-20261206, arms vary DS4_DECODE_INDEX_MMA.
# The hang watchdog runs beside every boot.
# Every boot: production.env (r68c: arena v2 128 MiB, FREE_BATCH, LAZY_CAPACITY, WARMUP_DECODE) + DS4_MOE_STATS=0, plus the
# arm's ENV=VAL; fresh prefix tier; GPU core dumps on (core-compose.yml) except kind gate (nsys; CUPTI disables cores).
# Watchdog on every boot. C6 before C1 (A1 class). session.sh splits at ',':
# a bare token continues the previous VAR=VAL (BUCKETS=31,36)
# kind: gate    DS4_NVTX=1, cold 404k prime, C6 --rounds 2 with a 6 s light capture 3 s into wave 1, then C1 --rounds 2
#               with a 2.5 s capture 0.4 s into wave 1 (the C1 wave is ~3.5 s), then 25k C6 WAVES=2 with a 3 s capture
#               1 s into the measured wave
#       gatec1  DS4_NVTX=1, C1 --rounds 2 only (cold agent-0 prefill in wave 0), 2.5 s capture 0.4 s into wave 1 (r73/r70 recapture)
#       id      prime, C6 --rounds 2, C1 --rounds 2, 25k C6 WAVES=2
#       c1id    C1 --rounds 2 (cold agent-0 prefill alone in wave 0), 25k C6 WAVES=2
#       poison  C6 --rounds 1, C1 --rounds 1
#       trace   = abx with trace-compose.yml (DS4_CONFIDENCE_TRACE=1 + cores; r76 policy check)
#       abx     prime, [C6 --rounds 2 unless NOC6=1], [C1 --rounds 2 unless NOC1=1], 25k C6 WAVES=2
#       essay   long_ctx.sh WORDS=127000 WAVES=2 SERVER=external (6 x 400k essays)
#       needle  cold 400k needles (tools/needles.py --seed 4102 --words 127000)
REPO=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine
export DS4_BENCH_OUT=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r76-20261207
label=$1; kind=$2; shift 2
if [ "$kind" = gate ] || [ "$kind" = gatec1 ]; then export DS4_EXTRA_COMPOSE="-f $DS4_BENCH_OUT/nsys-light.yml"
elif [ "$kind" = trace ]; then export DS4_EXTRA_COMPOSE="-f $DS4_BENCH_OUT/trace-compose.yml"
else export DS4_EXTRA_COMPOSE="-f $DS4_BENCH_OUT/core-compose.yml"; fi
WTD=
NOC6=0
NOC1=0
args=(); for a in "$@"; do case $a in DS4_IMAGE=*) export DS4_IMAGE=${a#DS4_IMAGE=};; WT=*) WTD=${a#WT=};; NOC6=*) NOC6=${a#NOC6=};; NOC1=*) NOC1=${a#NOC1=};; *=*) args+=("$a");; *) [ ${#args[@]} -gt 0 ] && args[-1]="${args[-1]},$a";; esac; done; set -- "${args[@]}"
: "${WTD:?WT= required}" "${DS4_IMAGE:?DS4_IMAGE= required}"
H=$WTD/benchmarks/harness
case $kind in gate|gatec1) set -- DS4_NVTX=1 "$@";; esac
GRAPH=1
source $H/lib.sh
O=$DS4_BENCH_OUT; HIST=$REPO/benchmarks/results/agents/vllm-gap-coding-20261205/histories.json
NS=/opt/nsys/target-linux-x64/nsys
rm -f "$O/DONE-$label" "$O/FAULT-$label" "$O/HANG-$label"
xb=$(xid_count)
{
echo "start $(date -Is) label=$label kind=$kind wt=$WTD image=$DS4_IMAGE image_id=$(docker image inspect $DS4_IMAGE --format '{{.Id}}') revision=$(docker image inspect $DS4_IMAGE --format '{{index .Config.Labels "org.opencontainers.image.revision"}}') noc6=$NOC6 args=DS4_MOE_STATS=0 $*"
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
faulted() { [ -e "$O/HANG-$label" ] || docker logs $SERVICE 2>&1 | grep -qE 'error 700|terminating worker|illegal memory|Could not retire|Warp MMU|POISON CHECK FAILED|engine marked unavailable' || [ "$(xid_count)" != "$xb" ]; }
wait_count() { # wait_count <file> <pattern> <n>
    until [ "$(grep -c "$2" "$1" 2>/dev/null)" -ge "$3" ]; do
        docker ps -q -f name=$SERVICE | grep -q . || return 1
        sleep 0.1
    done
}
cap() { # cap <name> <seconds>
    echo "nsys_start $1 $(date -Is)" >> "$O/$label.meta"
    docker exec $SERVICE $NS start --session=ds4 --sample=none -o /out/$1 --force-overwrite=true >> "$O/$label.nsys.log" 2>&1
    echo "nsys_started $1 $(date -Is)" >> "$O/$label.meta"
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
c6() { # c6 <waves>
    local r=0
    DS4_GPUS=1,2 SERVER=external CLIENTS=6 WAVES=$1 VARY=7 env -u SHELLOPTS bash $H/decode.sh "$label-c6-25k" > "$O/$label-c6-25k.summary" 2>&1 || r=$?
    [ $r != 0 ] && crc=$r
    echo "c6_rc=$r $(date -Is)" >> "$O/$label.meta"; snap final25k
}
ok() { [ $crc = 0 ] && ! faulted; }
vram_ts & vs=$!
rc=0; crc=0; wd=
echo "boot_start $(date -Is)" >> "$O/$label.meta"
if server_up DS4_MOE_STATS=0 "$@"; then
    echo "serving $(date -Is)" >> "$O/$label.meta"
    echo "vram_after_boot $(nvidia-smi --query-gpu=index,memory.free,memory.used --format=csv,noheader,nounits -i 1,2 | tr '\n' ' ')" >> "$O/$label.meta"
    docker logs $SERVICE 2>&1 | grep -E 'confidence policy|dense context|CUBLAS|cublas|decode arena v2|index select|INDEX_SELECT|meminfo' | head -60 > "$O/$label.bootlines"
    env_check; snap boot; metrics_poll & mp=$!
    [ $GRAPH = 1 ] && { env -u SHELLOPTS bash $O/watchdog.sh "$O" "$label" & wd=$!; }
    case $kind in
    gate)
        prime
        if ok; then
            uvpy long_decode.py --histories "$HIST" --clients 6 --output 768 --rounds 2 > "$O/$label.jsonl" 2> "$O/$label.err" & p=$!
            wait_count "$O/$label.jsonl" '"wave": ' 1 && sleep 3 && cap $label-c6 6
            wait $p || crc=$?
            echo "coding_rc=$crc $(date -Is)" >> "$O/$label.meta"; snap coding
        fi
        if ok; then
            uvpy long_decode.py --histories "$HIST" --clients 1 --output 768 --rounds 2 > "$O/$label-c1.jsonl" 2> "$O/$label-c1.err" & p=$!
            wait_count "$O/$label-c1.jsonl" '"wave": ' 1 && sleep 0.4 && cap $label-c1 2.5
            wait $p || crc=$?
            echo "coding-c1_rc=$crc $(date -Is)" >> "$O/$label.meta"; snap c1
        fi
        if ok; then
            c6 2 & p=$!
            wait_count "$O/$label-c6-25k-c6.jsonl" '"wave": ' 1 && sleep 1 && cap $label-25k 3
            wait $p
        fi ;;
    gatec1)
        uvpy long_decode.py --histories "$HIST" --clients 1 --output 768 --rounds 2 > "$O/$label-c1.jsonl" 2> "$O/$label-c1.err" & p=$!
        wait_count "$O/$label-c1.jsonl" '"wave": ' 1 && sleep 0.4 && cap $label-c1 2.5
        wait $p || crc=$?
        echo "coding-c1_rc=$crc $(date -Is)" >> "$O/$label.meta"; snap c1 ;;
    id)
        prime
        ok && coding 6 2 "" coding
        ok && coding 1 2 -c1 c1
        ok && c6 2 ;;
    c1id)
        coding 1 2 -c1 c1
        ok && c6 2 ;;
    poison)
        coding 6 1 "" coding
        ok && coding 1 1 -c1 c1 ;;
    abx|trace)
        prime
        [ $NOC6 = 1 ] || { ok && coding 6 2 "" coding; }
        [ $NOC1 = 1 ] || { ok && coding 1 2 -c1 c1; }
        ok && c6 2 ;;
    essay)
        SERVER=external WORDS=127000 WAVES=2 env -u SHELLOPTS bash $H/long_ctx.sh "$label-400k" > "$O/$label-400k.out" 2>&1 || crc=$?
        grep -q 'request_errors=0' "$O/$label-400k.out" || crc=${crc/#0/9}
        echo "essay_rc=$crc $(date -Is)" >> "$O/$label.meta" ;;
    needle)
        python3 $REPO/tools/needles.py --seed 4102 --words 127000 > "$O/$label-needles-400k.jsonl" 2>&1 || crc=$?
        echo "needles_400k $(grep summary "$O/$label-needles-400k.jsonl") $(date -Is)" >> "$O/$label.meta" ;;
    esac
    snap final
    [ -n "$wd" ] && kill $wd 2>/dev/null
    kill $mp 2>/dev/null
    faulted && touch "$O/FAULT-$label"
    sleep 3
    docker logs -t $SERVICE > "$O/$label.server.log" 2>&1; server_down
else rc=1; echo "server_up failed" >> "$O/$label.meta"; docker logs -t $SERVICE > "$O/$label.server.log" 2>&1; server_down; fi
kill $vs 2>/dev/null
log="$O/$label.server.log"
ls -la "$O/prefix-scratch" > "$O/$label.prefixls" 2>&1
n=0; for f in "$O"/prefix-scratch/core.*; do [ -e "$f" ] || continue; cp -a "$f" "/tmp/r76/cores/$label.$(basename $f)"; n=$((n+1)); done
xa=$(xid_count)
journalctl -k -b --no-pager 2>/dev/null | grep -i xid | tail -n $((xa-xb)) > "$O/$label.xid"
oom=$(grep -c -i 'out of memory' "$log"); rec=$(grep -c 'MoE allocation OOM' "$log"); exh=$(grep -c 'recovery=exhausted' "$log")
scr=$(grep -c -E 'scratch recovery|scratch OOM' "$log")
err=$(grep -c -E 'error 700|terminating worker|illegal memory|Could not retire|LSE writes|Warp MMU|POISON CHECK FAILED|engine marked unavailable' "$log")
refused=$(grep -c 'decode arena v2: DS4_DECODE_ARENA=2 refused' "$log")
echo "feature_lines=$(grep -o -E 'context-parallel decode index[^;]*|decode MoE path: [^;]*|resident no-wait: plan mismatch[^;]*' "$log" | sed 's/[0-9]\+/N/g' | sort | uniq -c | sort -rn | head -12 | tr '\n' ';')" >> "$O/$label.meta"
echo "arena_lines=$(grep -o 'decode arena v2: [a-z]*[^,]*' "$log" | sort | uniq -c | tr '\n' ';')" >> "$O/$label.meta"
{ echo "cores_copied=$n"; echo "out_of_memory_lines=$oom moe_oom_retry_lines=$rec exhausted=$exh scratch_recovery_lines=$scr fatal_lines=$err arena2_refused=$refused client_rc=$crc hang=$([ -e $O/HANG-$label ] && echo 1 || echo 0)"
  echo "xid_after=$xa"; echo "rc=$rc end $(date -Is)"; } >> "$O/$label.meta"
{ [ "$xa" != "$xb" ] || [ "$n" != 0 ] || [ "$err" != 0 ] || [ "$crc" != 0 ] || [ "$rc" != 0 ] || [ -e "$O/HANG-$label" ]; } && touch "$O/FAULT-$label"
gzip -f "$log"
echo $rc > "$O/DONE-$label"
