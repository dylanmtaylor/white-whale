#!/bin/bash
# Session S driver (plan turn-ttft-round2 §8, round 5 on white-whale:34713c6): G-0 (NO_RESTORE), boot E (ud1 first
# check, udx1, ud2, udx2, udm1, udm1s; poller), boot W (same order), then select / KE cold pick / guard E c1, then
# STEP=end (production restored on white-whale:latest = 32cd104, LiteLLM smoke). Any failure restores production.
cd /home/theo/llm/white-whale || exit 2
S=$PWD/benchmarks/results/agents/session-s-20261213
export WW_IMAGE=white-whale:34713c6
log() { echo "$(date -Is) $*" >> "$S/run.log"; }
finish() {
    log "end: STEP=end"
    LITELLM_BASE=http://127.0.0.1:4000 LITELLM_MODEL="DeepSeek V4.1 Flash (Rust TP2)" WW_BENCH_OUT=$S STOP_PRODUCTION=1 \
        env -u SHELLOPTS bash benchmarks/harness/turn_ttft.sh STEP=end > "$S/end.log" 2>&1
    log "end rc=$?; production: $(docker ps --format '{{.Names}} {{.Image}} {{.Status}}' | grep '^white-whale ')"
    docker ps --format '{{.Names}}' | grep -qx white-whale || { log "production not up: tools/ww up"; python3 tools/ww up >> "$S/run.log" 2>&1; }
}
trap finish EXIT
steps() { local a=$1
    printf '%s\n' "STEP=ud1 ARM=$a" "STEP=ud1 ARM=$a RESEND=drop-reasoning RUN=udx1" "STEP=ud2 ARM=$a" \
        "STEP=ud2 ARM=$a RESEND=drop-reasoning RUN=udx2" "STEP=udm1 ARM=$a SEED=4242" "STEP=udm1s ARM=$a SEED=4243"
}
run_queue() { local name=$1 tag=$2; shift 2
    rm -f "$S/STOPPOLL-$tag"
    python3 -I "$S/poll_requests.py" "$S/requests-$tag.jsonl" "$S/STOPPOLL-$tag" &
    env -u SHELLOPTS bash "$S/queue.sh" "$name" "$@" > "$S/queue-$name.log" 2>&1; local rc=$?
    touch "$S/STOPPOLL-$tag"; wait
    return $rc
}
if [ "${SKIP_G0:-0}" != 1 ]; then
    log "g0 start"; env -u SHELLOPTS bash "$S/g0.sh" >> "$S/run.log" 2>&1 || { log "g0 failed"; exit 1; }
    log "g0 done: $(paste -sd' ' "$S/G0/plan.done")"
fi
docker ps --format '{{.Names}}' | grep -qx 'white-whale-bench' && { log "bench container still runs after G-0"; exit 1; }
mapfile -t E < <(steps E); mapfile -t W < <(steps W)
run_queue E E "STEP=boot ARM=E" "${E[@]}" || { log "queue E failed"; exit 1; }; log "queue E done"
run_queue W W "STEP=boot ARM=W" "${W[@]}" || { log "queue W failed"; exit 1; }; log "queue W done"
env -u SHELLOPTS bash "$S/queue.sh" G "STEP=select KIND=own-exact SRC=E SRC_STEP=ud1" \
    "STEP=cold ARM=KE PICK=1 KIND=own-exact" "STEP=guard ARM=E PHASE=c1" > "$S/queue-G.log" 2>&1
log "queue G rc=$?"
