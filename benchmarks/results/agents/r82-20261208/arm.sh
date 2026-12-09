#!/bin/bash
# r82 (2026-12-08, copied from r81): paths -> r82-20261208, cores -> /tmp/r82/cores, nsys-light.yml (from r80) -> /tmp/r82/nsys.
# arm.sh <label> <kind> WT=<worktree> DS4_IMAGE=img [ENV=VAL...]   (R3-2/R3-4 kernel levers, 2026-12-06; from R3-1 arm.sh)
# r76 (from r75): nsys captures -> /tmp/r80/nsys (nsys-light.yml), GPU cores -> /tmp/r79/cores. At serving: boot lines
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
#       lanes    r80: lanes go-on (2 x 60k, 2 x 196k concurrent cold pairs, two seeds each); lanesns: nsys 2 x 60k pair window
#       full     r80: abxn, then prompts (cold single prompts) on the same boot, then (ESSAY=1) the essays
# r78 (2026-12-08, production image only):
#       quality  harness quality.sh SERVER=external (GSM8K-200, HumanEval-164, needles 100k/400k/100k-2k, as r68c), then
#                PI=1: Pi edit trials 0..2 (benchmarks/pi-edit, private copy /tmp/r79-pi)
#       prompts  cold single prompts (Dec 4 seeds): warm-up 5000,602047, then 19000,602041 62000,602042 160000,602043
#                and a second sample 19000,5817 62000,5818 160000,5819 (metrics on: reused must be 0)
#       primet   prime only (pass DS4_PREFILL_TIMING=1 as an arm arg for the per-chunk host split)
#       primens  nsys light (DS4_NVTX=1) prime with capture windows: CAPS="<delay_s>:<dur_s> ..." measured from the
#                moment /metrics shows 6 prefilling sessions (default "20:8 100:8 188:14")
#       six      six_cold.py --seed SIXSEED (default 880001) --words SIXWORDS (127000): six concurrent cold prompts, per-stream TTFT
#       abxn     r79: abx (prime, C6 404k x2, C1 x2, 25k x2), then nhash on the same boot (fresh prefix tier, so the
#                100k needle prompts are computed cold): the prompt-path output-class check
#       nhash    needle_hash.py --seed 3901 --words 32000 (100k needles, depths NDEPTHS, default 0.3,0.95): content/reasoning hashes
# XCOMPOSE=<file> adds one more compose file (e.g. a DS4_PEER_PAGES_MIB env override).
REPO=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine
export DS4_BENCH_OUT=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r82-20261208
label=$1; kind=$2; shift 2
if [ "$kind" = gate ] || [ "$kind" = gatec1 ] || [ "$kind" = primens ] || [ "$kind" = lanesns ]; then export DS4_EXTRA_COMPOSE="-f $DS4_BENCH_OUT/nsys-light.yml"
elif [ "$kind" = trace ]; then export DS4_EXTRA_COMPOSE="-f $DS4_BENCH_OUT/trace-compose.yml"
else export DS4_EXTRA_COMPOSE="-f $DS4_BENCH_OUT/core-compose.yml"; fi
WTD=
NOC6=0
NOC1=0
ESSAY=0
XC=
args=(); for a in "$@"; do case $a in XCOMPOSE=*) XC=${a#XCOMPOSE=};; DS4_IMAGE=*) export DS4_IMAGE=${a#DS4_IMAGE=};; WT=*) WTD=${a#WT=};; NOC6=*) NOC6=${a#NOC6=};; NOC1=*) NOC1=${a#NOC1=};; ESSAY=*) ESSAY=${a#ESSAY=};; AGENTS=*) AGENTS=${a#AGENTS=};; *=*) args+=("$a");; *) [ ${#args[@]} -gt 0 ] && args[-1]="${args[-1]},$a";; esac; done; set -- "${args[@]}"
: "${WTD:?WT= required}" "${DS4_IMAGE:?DS4_IMAGE= required}"
H=$WTD/benchmarks/harness
case $kind in gate|gatec1|primens|lanesns) set -- DS4_NVTX=1 "$@";; esac
[ -n "$XC" ] && export DS4_EXTRA_COMPOSE="$DS4_EXTRA_COMPOSE -f $XC"
GRAPH=1
source $H/lib.sh
O=$DS4_BENCH_OUT; HIST=$REPO/benchmarks/results/agents/vllm-gap-coding-20261205/histories.json
NS=/opt/nsys/target-linux-x64/nsys
rm -f "$O/DONE-$label" "$O/FAULT-$label" "$O/HANG-$label"
xb=$(xid_count)
{
echo "start $(date -Is) label=$label kind=$kind xcompose=$XC wt=$WTD image=$DS4_IMAGE image_id=$(docker image inspect $DS4_IMAGE --format '{{.Id}}') revision=$(docker image inspect $DS4_IMAGE --format '{{index .Config.Labels "org.opencontainers.image.revision"}}') noc6=$NOC6 args=DS4_MOE_STATS=0 $*"
echo "xid_before=$xb"
nvidia-smi --query-gpu=index,power.limit --format=csv,noheader
nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader -i 1,2
} > "$O/$label.meta"
load_key
uvpy() { (cd $WTD/tools && uv run -q --with tokenizers==0.22.2 python "$@"); }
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
# r81: one needle round (depths 0.3 / 0.95, cold); HTTP 500 "out of memory" responses are counted (nhash_oom_<tag>=N), not
# client failures, so the boot continues; any other failure sets crc. Output <label>-<tag>.jsonl.
nhash_run() { # nhash_run <seed> <tag>
    local r=0
    python3 -I $O/needle_hash.py --seed $1 --words 32000 --depths 0.3,0.95 > "$O/$label-$2.jsonl" 2> "$O/$label-$2.err" || r=$?
    local n=$(grep -c '"http_error": 500.*out of memory' "$O/$label-$2.jsonl")
    local e=$(grep -c '"http_error"' "$O/$label-$2.jsonl")
    [ $r != 0 ] && [ "$n" != "$e" ] && crc=$r
    echo "$2_rc=$r nhash_oom_$2=$n nhash_err_$2=$e $(date -Is)" >> "$O/$label.meta"; snap $2
}
# r81: one oversize request (max_tokens beyond the context: HTTP 400) and one with a bad key (401); status codes to meta.
errreq() {
    local b='{"model":"DeepSeek V4.1 Flash","messages":[{"role":"user","content":"hi"}],"max_tokens":100000000}'
    local c400=$(curl -s -o "$O/$label-err400.json" -w '%{http_code}' -m 30 -H "Authorization: Bearer $API_KEY" -H 'Content-Type: application/json' -d "$b" http://127.0.0.1:8001/v1/chat/completions)
    local c401=$(curl -s -o "$O/$label-err401.json" -w '%{http_code}' -m 30 -H "Authorization: Bearer sk-not-the-key" -H 'Content-Type: application/json' -d "$b" http://127.0.0.1:8001/v1/chat/completions)
    echo "errreq http_400=$c400 http_401=$c401 $(date -Is)" >> "$O/$label.meta"; sleep 1; snap errreq
}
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
    abx|trace|abxn|full|oom)
        prime
        [ $NOC6 = 1 ] || { ok && coding 6 2 "" coding; }
        [ $NOC1 = 1 ] || { ok && coding 1 2 -c1 c1; }
        ok && c6 2
        if { [ $kind = abxn ] || [ $kind = full ] || [ $kind = oom ]; } && ok; then
            nhash_run 3901 nhash
        fi
        if [ $kind = full ] && ok; then  # r80: single cold prompts (60k / 196k / 505k, two samples), then the essays
            python3 $WTD/tools/cold_prefill.py --timing-only 5000,602047 > "$O/$label.warm" 2>&1 || crc=$?
            ok && { python3 $WTD/tools/cold_prefill.py 19000,602041 62000,602042 160000,602043 > "$O/$label-a.jsonl" 2> "$O/$label-a.err" || crc=$?; }
            snap prompts-a
            ok && { python3 $WTD/tools/cold_prefill.py 19000,5817 62000,5818 160000,5819 > "$O/$label-b.jsonl" 2> "$O/$label-b.err" || crc=$?; }
            echo "prompts_rc=$crc $(date -Is)" >> "$O/$label.meta"; snap prompts-b
            if [ $ESSAY = 1 ] && ok; then
                SERVER=external WORDS=127000 WAVES=2 env -u SHELLOPTS bash $H/long_ctx.sh "$label-400k" > "$O/$label-400k.out" 2>&1 || crc=$?
                grep -q 'request_errors=0' "$O/$label-400k.out" || crc=${crc/#0/9}
                echo "essay_rc=$crc $(date -Is)" >> "$O/$label.meta"; snap essay
            fi
        fi
        if [ $kind = oom ] && ok; then  # r81: three more cold 100k needle rounds (new seeds), then one 400 and one 401 request
            for sd in 3902 3903 3904; do ok && nhash_run $sd nhashx-$sd; done
            errreq
        fi ;;
    essay)
        SERVER=external WORDS=127000 WAVES=2 env -u SHELLOPTS bash $H/long_ctx.sh "$label-400k" > "$O/$label-400k.out" 2>&1 || crc=$?
        grep -q 'request_errors=0' "$O/$label-400k.out" || crc=${crc/#0/9}
        echo "essay_rc=$crc $(date -Is)" >> "$O/$label.meta" ;;
    quality)
        SERVER=external env -u SHELLOPTS bash $H/quality.sh "$label" > "$O/$label-quality.out" 2>&1 || crc=$?
        echo "quality_rc=$crc $(date -Is)" >> "$O/$label.meta"; snap quality
        if [ "${PI:-0}" = 1 ] && ok; then
            for i in 0 1 2; do
                (cd /tmp/r79-pi && LITELLM_MASTER_KEY=$API_KEY timeout 400 python3 -c 'import json,os,sys,trial; print(json.dumps(trial.one(os.environ["LITELLM_MASTER_KEY"], int(sys.argv[1]))))' $i) > "$O/$label-pi-$i.json" 2> "$O/$label-pi-$i.err"
                echo "pi_$i rc=$? $(date -Is)" >> "$O/$label.meta"
            done
            snap pi
        fi ;;
    prompts)
        python3 $WTD/tools/cold_prefill.py --timing-only 5000,602047 > "$O/$label.warm" 2>&1 || crc=$?
        ok && { python3 $WTD/tools/cold_prefill.py 19000,602041 62000,602042 160000,602043 > "$O/$label-a.jsonl" 2> "$O/$label-a.err" || crc=$?; }
        snap prompts-a
        ok && { python3 $WTD/tools/cold_prefill.py 19000,5817 62000,5818 160000,5819 > "$O/$label-b.jsonl" 2> "$O/$label-b.err" || crc=$?; }
        echo "prompts_rc=$crc $(date -Is)" >> "$O/$label.meta"; snap prompts-b ;;
    primet)
        prime ;;
    lanes)  # r80 lanes go-on: warm-up, then two concurrent cold prompts (six_cold.py --clients 2): 2 x 60k, 2 x 196k, twice
        python3 $WTD/tools/cold_prefill.py --timing-only 5000,602047 > "$O/$label.warm" 2>&1 || crc=$?
        for ws in 19000:710001 62000:710011 19000:710021 62000:710031; do
            ok || break
            python3 -I $O/six_cold.py --clients 2 --max-tokens 8 --words ${ws%%:*} --seed ${ws#*:} >> "$O/$label-lanes.jsonl" 2>> "$O/$label-lanes.err" || crc=$?
            echo "lanes_${ws%%:*}_${ws#*:} rc=$crc $(date -Is)" >> "$O/$label.meta"; snap lanes-${ws%%:*}-${ws#*:}
        done ;;
    mixed)  # r80 starvation probe: warm-up, then (long cold 196k at t=0, short cold ~5k at t=4 s) twice
        python3 $WTD/tools/cold_prefill.py --timing-only 5000,602047 > "$O/$label.warm" 2>&1 || crc=$?
        for sd in 720001 720011; do
            ok || break
            python3 -I $O/mixed_short.py --seed $sd >> "$O/$label-mixed.jsonl" 2>> "$O/$label-mixed.err" || crc=$?
            echo "mixed_$sd rc=$crc $(date -Is)" >> "$O/$label.meta"
        done; snap mixed
        if [ "${AGENTS:-0}" = 1 ]; then  # r81: agents-pattern probe (five agents' short turns + one cold 404k), two seeds
            for sd in 730001 730011; do
                ok || break
                python3 -I $O/agents_probe.py --seed $sd >> "$O/$label-agents.jsonl" 2>> "$O/$label-agents.err" || crc=$?
                echo "agents_$sd rc=$crc $(date -Is)" >> "$O/$label.meta"; snap agents-$sd
            done
        fi ;;
    hog)  # r81 forced-pressure reproduction: warm-up, then per seed: a cold 100k needle (depth 0.3) normally, then a VRAM hog
          # (hog.cu, /tmp/r81/hog/hog) on host GPUs 1 and 2 (by UUID) leaving HOG_KEEP MiB free (default 200), then the
          # depth-0.95 needle under the hog, then the hog releases. Seeds 3901, 3902. Hog output to <label>-hog.log.
        python3 $WTD/tools/cold_prefill.py --timing-only 5000,602047 > "$O/$label.warm" 2>&1 || crc=$?
        for sd in 3901 3902; do
            ok || break
            python3 -I $O/needle_hash.py --seed $sd --words 32000 --depths 0.3 >> "$O/$label-hog$sd.jsonl" 2>> "$O/$label-hog.err" || crc=$?
            rm -f /tmp/r81/hog/stop; hp=()
            for u in GPU-be8d705d-f8bc-da51-581c-d9391a90a9f6 GPU-3779f614-bbb2-d23b-42ec-bcdb441956f1; do
                CUDA_VISIBLE_DEVICES=$u /tmp/r81/hog/hog ${HOG_KEEP:-200} /tmp/r81/hog/stop >> "$O/$label-hog.log" 2>&1 & hp+=($!)
            done
            for _ in $(seq 300); do [ "$(grep -c allocated "$O/$label-hog.log")" -ge $(( ${#hp[@]} * (sd - 3900) )) ] && break; sleep 0.2; done
            echo "hog_on seed=$sd $(date -Is) $(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits -i 1,2 | tr '\n' ' ')" >> "$O/$label.meta"
            python3 -I $O/needle_hash.py --seed $sd --words 32000 --depths 0.95 >> "$O/$label-hog$sd.jsonl" 2>> "$O/$label-hog.err"; r=$?
            touch /tmp/r81/hog/stop; wait "${hp[@]}"
            echo "hog_off seed=$sd rc=$r http_500=$(grep -c '"http_error": 500' "$O/$label-hog$sd.jsonl") $(date -Is)" >> "$O/$label.meta"; snap hog-$sd
        done ;;
    lanesns)  # r80: nsys light capture of a 2 x 60k pair step window (3 s, 4 s after both sessions prefill)
        python3 $WTD/tools/cold_prefill.py --timing-only 5000,602047 > "$O/$label.warm" 2>&1 || crc=$?
        python3 -I $O/six_cold.py --clients 2 --max-tokens 8 --words ${LNS_WORDS:-19000} --seed 710041 > "$O/$label-lanes.jsonl" 2> "$O/$label-lanes.err" & pp=$!
        until curl -s -m 5 -H "Authorization: Bearer $API_KEY" http://127.0.0.1:8001/metrics | python3 -c 'import json,sys; sys.exit(0 if json.load(sys.stdin).get("prefilling",0)>=2 else 1)' 2>/dev/null; do
            kill -0 $pp 2>/dev/null || break; sleep 0.2; done
        echo "two_prefilling $(date -Is)" >> "$O/$label.meta"
        sleep ${LNS_DELAY:-4}; cap $label-pair ${LNS_DUR:-3}
        wait $pp || crc=$?; snap lanes ;;
    primens)
        prime & pp=$!
        until curl -s -m 5 -H "Authorization: Bearer $API_KEY" http://127.0.0.1:8001/metrics | python3 -c 'import json,sys; sys.exit(0 if json.load(sys.stdin).get("prefilling",0)>=6 else 1)' 2>/dev/null; do
            kill -0 $pp 2>/dev/null || break; sleep 0.5; done
        t0=$(date +%s.%N); echo "six_prefilling $(date -Is) t0=$t0" >> "$O/$label.meta"
        for c in ${CAPS:-20:8 100:8 188:14}; do
            d=${c%%:*}; u=${c#*:}
            w=$(echo "$t0 + $d - $(date +%s.%N)" | bc); [ "${w:0:1}" = - ] || sleep $w
            cap $label-p$d $u
        done
        wait $pp ;;
    six)
        python3 -I $O/six_cold.py --seed ${SIXSEED:-880001} --words ${SIXWORDS:-127000} > "$O/$label-six.jsonl" 2> "$O/$label-six.err" || crc=$?
        echo "six_rc=$crc $(date -Is)" >> "$O/$label.meta"; snap six ;;
    nhash)
        nhash_run 3901 nhash ;;
    needle)
        python3 $WTD/tools/needles.py --seed 4102 --words 127000 > "$O/$label-needles-400k.jsonl" 2>&1 || crc=$?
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
n=0; for f in "$O"/prefix-scratch/core.*; do [ -e "$f" ] || continue; cp -a "$f" "/tmp/r82/cores/$label.$(basename $f)"; n=$((n+1)); done
xa=$(xid_count)
journalctl -k -b --no-pager 2>/dev/null | grep -i xid | tail -n $((xa-xb)) > "$O/$label.xid"
oom=$(grep -c -i 'out of memory' "$log"); rec=$(grep -c 'MoE allocation OOM' "$log"); exh=$(grep -c 'recovery=exhausted' "$log")
scr=$(grep -c -E 'scratch recovery|scratch OOM' "$log"); dsr=$(grep -c 'scratch recovery: dense-scratch' "$log"); rqe=$(grep -c 'request error id=' "$log")
err=$(grep -c -E 'error 700|terminating worker|illegal memory|Could not retire|LSE writes|Warp MMU|POISON CHECK FAILED|engine marked unavailable' "$log")
refused=$(grep -c 'decode arena v2: DS4_DECODE_ARENA=2 refused' "$log")
echo "feature_lines=$(grep -o -E 'context-parallel decode index[^;]*|decode MoE path: [^;]*|resident no-wait: plan mismatch[^;]*' "$log" | sed 's/[0-9]\+/N/g' | sort | uniq -c | sort -rn | head -12 | tr '\n' ';')" >> "$O/$label.meta"
echo "arena_lines=$(grep -o 'decode arena v2: [a-z]*[^,]*' "$log" | sort | uniq -c | tr '\n' ';')" >> "$O/$label.meta"
{ echo "cores_copied=$n"; echo "out_of_memory_lines=$oom moe_oom_retry_lines=$rec exhausted=$exh scratch_recovery_lines=$scr dense_scratch_recovery_lines=$dsr request_error_lines=$rqe fatal_lines=$err arena2_refused=$refused client_rc=$crc hang=$([ -e $O/HANG-$label ] && echo 1 || echo 0)"
  echo "xid_after=$xa"; echo "rc=$rc end $(date -Is)"; } >> "$O/$label.meta"
{ [ "$xa" != "$xb" ] || [ "$n" != 0 ] || [ "$err" != 0 ] || [ "$crc" != 0 ] || [ "$rc" != 0 ] || [ -e "$O/HANG-$label" ]; } && touch "$O/FAULT-$label"
gzip -f "$log"
echo $rc > "$O/DONE-$label"
