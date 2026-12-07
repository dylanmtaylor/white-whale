#!/bin/bash
# arm.sh <label> <kind> WT=<worktree> DS4_IMAGE=img [ENV=VAL...]   (r70 C1 levers, 2026-12-06: hop-fusion poller timeout /
# disable lines count as fatal, hop fusion / HC side stream / prompt release boot lines in feature_lines, the
# 'prompt buffers released' lines go to <label>.pbr-lines. From r69 (early staging / fetch split; from R4-1;
# adds kind poison2 = prime + one C6 wave, and the r69 boot lines in feature_lines. R4-1 header:
# (R4-1 DS4_TP_DENSE=0, 2026-12-06; from R3-4a arm.sh,
# adds the container command (chunk size) to .meta; watchdog.sh wraps harness/hang/hang_watchdog.sh)
# R3-4a: WT=/tmp/ds4-spec-k DS4_IMAGE=ds4-flash-rs:tp2-r68d-spec-20261206 (branch image, default-off); X adds DS4_SPEC_K_SOLO=9.
# The hang watchdog runs beside every boot.
# Every boot: production.env (r68c: arena v2 128 MiB, FREE_BATCH, LAZY_CAPACITY, WARMUP_DECODE) + DS4_MOE_STATS=0, plus the
# arm's ENV=VAL; fresh prefix tier; GPU core dumps on (core-compose.yml) except kind gate (nsys; CUPTI disables cores).
# Watchdog on every boot. C6 before C1 (A1 class). session.sh splits at ',':
# a bare token continues the previous VAR=VAL (BUCKETS=31,36)
# kind: gatec1  DS4_NVTX=1, C1 --rounds 2 only, 2.5 s capture 0.4 s into wave 1 (r70)
#       gate    DS4_NVTX=1, cold 404k prime, C6 --rounds 2 with a 6 s light capture 3 s into wave 1, then C1 --rounds 2
#               with a 2.5 s capture 0.4 s into wave 1 (the C1 wave is ~3.5 s)
#       id      prime, C6 --rounds 2, C1 --rounds 2, 25k C6 WAVES=2
#       c1id    C1 --rounds 2 (cold agent-0 prefill alone in wave 0), 25k C6 WAVES=2
#       poison  C6 --rounds 1, C1 --rounds 1
#       verify  prime, C6 --rounds 1, C1 --rounds 1, 25k C6 WAVES=1 (r73 meminfo verify boot)
#       poison2 prime, C6 --rounds 1 (r69 poison boots)
#       abx     prime, [C6 --rounds 2 unless NOC6=1], C1 --rounds 2, 25k C6 WAVES=2
#       essay   long_ctx.sh WORDS=127000 WAVES=2 SERVER=external (6 x 400k essays)
#       needle  cold 400k needles (tools/needles.py --seed 4102 --words 127000)
REPO=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine
export DS4_BENCH_OUT=$REPO/benchmarks/results/agents/r73-20261207
label=$1; kind=$2; shift 2
if [ "$kind" = gate ] || [ "$kind" = gatec1 ]; then export DS4_EXTRA_COMPOSE="-f $DS4_BENCH_OUT/nsys-light.yml"
else export DS4_EXTRA_COMPOSE="-f $DS4_BENCH_OUT/core-compose.yml"; fi
WTD=
NOC6=0
args=(); for a in "$@"; do case $a in DS4_IMAGE=*) export DS4_IMAGE=${a#DS4_IMAGE=};; WT=*) WTD=${a#WT=};; NOC6=*) NOC6=${a#NOC6=};; *=*) args+=("$a");; *) [ ${#args[@]} -gt 0 ] && args[-1]="${args[-1]},$a";; esac; done; set -- "${args[@]}"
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
env_check() { docker exec $SERVICE env | grep -E '^CUDA_|^DS4_' | sort > "$O/$label.env"; echo "container_cmd=$(docker inspect $SERVICE --format '{{json .Config.Cmd}}')" >> "$O/$label.meta"; }
faulted() { [ -e "$O/HANG-$label" ] || docker logs $SERVICE 2>&1 | grep -qE 'error 700|terminating worker|illegal memory|Could not retire|Warp MMU|POISON CHECK FAILED|engine marked unavailable|hop fusion: poller timeout|hop fusion: disabled for the process' || [ "$(xid_count)" != "$xb" ]; }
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
    env_check; metrics_poll & mp=$!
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
        fi ;;
    gatec1)
        # r70: C1-only light capture (the G1/GS C1 captures of the gate boots lost their kernel records); wave 0 is the
        # cold agent-0 prefill + warm-up, the 2.5 s capture starts 0.4 s into wave 1, as in kind gate.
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
    verify)
        # r73: meminfo verify boot (prime, one C6 wave, one C1 wave, one 25k wave)
        prime
        ok && coding 6 1 "" coding
        ok && coding 1 1 -c1 c1
        ok && c6 1 ;;
    poison2)
        prime
        ok && coding 6 1 "" coding ;;
    poison)
        coding 6 1 "" coding
        ok && coding 1 1 -c1 c1 ;;
    abx)
        prime
        [ $NOC6 = 1 ] || { ok && coding 6 2 "" coding; }
        ok && coding 1 2 -c1 c1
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
n=0; for f in "$O"/prefix-scratch/core.*; do [ -e "$f" ] || continue; cp -a "$f" "$O/$label.$(basename $f)"; n=$((n+1)); done
xa=$(xid_count)
journalctl -k -b --no-pager 2>/dev/null | grep -i xid | tail -n $((xa-xb)) > "$O/$label.xid"
oom=$(grep -c -i 'out of memory' "$log"); rec=$(grep -c 'MoE allocation OOM' "$log"); exh=$(grep -c 'recovery=exhausted' "$log")
scr=$(grep -c -E 'scratch recovery|scratch OOM' "$log")
err=$(grep -c -E 'error 700|terminating worker|illegal memory|Could not retire|LSE writes|Warp MMU|POISON CHECK FAILED|engine marked unavailable|hop fusion: poller timeout|hop fusion: disabled for the process' "$log")
refused=$(grep -c 'decode arena v2: DS4_DECODE_ARENA=2 refused' "$log")
echo "feature_lines=$(grep -o -E 'context-parallel decode index[^;]*|decode MoE path: [^;]*|decode MoE entry: [^(;]*|fetch split: [^;]*|resident no-wait: plan mismatch[^;]*|hop fusion: [^;]*|fused residual boundaries: [^;(]*|prompt buffer release[^;]*|decode TP[^;]*|head-parallel decode[^;]*' "$log" | sed 's/[0-9]\+/N/g' | sort | uniq -c | sort -rn | head -12 | tr '\n' ';')" >> "$O/$label.meta"
grep "prompt buffers released" "$log" > "$O/$label.pbr-lines"
echo "spec_width_lines=$(grep -c 'speculation width:' "$log") $(grep -o 'speculation width:.*' "$log" | head -1)" >> "$O/$label.meta"
echo "arena_lines=$(grep -o 'decode arena v2: [a-z]*[^,]*' "$log" | sort | uniq -c | tr '\n' ';')" >> "$O/$label.meta"
{ echo "cores_copied=$n"; echo "out_of_memory_lines=$oom moe_oom_retry_lines=$rec exhausted=$exh scratch_recovery_lines=$scr fatal_lines=$err arena2_refused=$refused client_rc=$crc hang=$([ -e $O/HANG-$label ] && echo 1 || echo 0)"
  echo "xid_after=$xa"; echo "rc=$rc end $(date -Is)"; } >> "$O/$label.meta"
{ [ "$xa" != "$xb" ] || [ "$n" != 0 ] || [ "$err" != 0 ] || [ "$crc" != 0 ] || [ "$rc" != 0 ] || [ -e "$O/HANG-$label" ]; } && touch "$O/FAULT-$label"
gzip -f "$log"
echo $rc > "$O/DONE-$label"
