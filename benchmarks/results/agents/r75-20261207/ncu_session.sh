#!/bin/bash
# r75 step 3: one ncu boot on the production image: C1 404k (warm-up + 1 wave, profiled window in the measured wave),
# then C6 404k (same). Window: until PER profiled kernels or MAXS seconds. Production restored at the end.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r75-20261207
REPO=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine
export DS4_BENCH_OUT=$O DS4_IMAGE=ds4-flash-rs:tp2-r73-20261207 DS4_EXTRA_COMPOSE="-f $O/ncu.yml"
source $REPO/benchmarks/harness/lib.sh
PER=${PER:-700}; MAXS=${MAXS:-1200}
HIST=$REPO/benchmarks/results/agents/vllm-gap-coding-20261205/histories.json
M=$O/NCU.meta; : > $M
uvpy() { (cd $REPO/tools && uv run -q --with tokenizers==0.22.2 python "$@"); }
prof() { docker logs $SERVICE 2>&1 | grep -c '==PROF== Profiling'; }
window() { # window <name>
    local b=$(prof) t0=$(date +%s)
    touch $O/prefix-scratch/ncu.on; echo "window_on $1 $(date -Is) profiled_before=$b" >> $M
    while [ $(( $(prof) - b )) -lt $PER ] && [ $(( $(date +%s) - t0 )) -lt $MAXS ]; do
        docker ps -q -f name=$SERVICE | grep -q . || break; sleep 10; done
    rm -f $O/prefix-scratch/ncu.on; echo "window_off $1 $(date -Is) profiled=$(( $(prof) - b ))" >> $M
}
wave() { # wave <clients> <suffix>
    uvpy long_decode.py --histories "$HIST" --clients $1 --output 768 --rounds 1 > "$O/NCU$2.jsonl" 2> "$O/NCU$2.err" & local p=$!
    until [ "$(grep -c '"wave": ' "$O/NCU$2.jsonl" 2>/dev/null)" -ge 1 ]; do docker ps -q -f name=$SERVICE | grep -q . || break; sleep 1; done
    sleep 2; window $2; wait $p; echo "wave$2_rc=$? $(date -Is)" >> $M
}
xb=$(xid_count); echo "start $(date -Is) image=$DS4_IMAGE xid_before=$xb" >> $M
if server_up DS4_MOE_STATS=0 DS4_HOP_FUSION_MODE=event DS4_HOP_FUSION_TIMEOUT_MS=600000; then
    echo "serving $(date -Is)" >> $M
    docker exec $SERVICE env | grep -E '^CUDA_|^DS4_' | sort > $O/NCU.env
    wave 1 -c1
    wave 6 -c6
    docker logs -t $SERVICE > $O/NCU.server.log 2>&1
    echo "stopping $(date -Is)" >> $M
    server_down
    docker run --rm --entrypoint chown -v $O/prefix-scratch:/x -v /tmp/r75/ncu:/y $DS4_IMAGE -R $(id -u):$(id -g) /x /y
    echo "stopped $(date -Is)" >> $M
else echo "server_up failed" >> $M; docker logs -t $SERVICE > $O/NCU.server.log 2>&1; server_down; fi
echo "xid_after=$(xid_count)" >> $M
ls -la /tmp/r75/ncu >> $M
restore_production
echo "restored $(date -Is) $(docker ps --format '{{.Names}} {{.Image}}' | grep dsv41)" >> $M
touch $O/NCU-DONE
