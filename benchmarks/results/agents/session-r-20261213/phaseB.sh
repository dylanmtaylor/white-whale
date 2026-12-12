#!/bin/bash
# Session R phase B (plan turn-ttft-round2 §7): the rest of the E boot (held from phase A), then the W boot, same step
# order; a 1 s /metrics requests[] poller per boot (multi-client rows carry no per-row waits). QMT / QMT2 on E.
cd /home/theo/llm/white-whale || exit 2
S=$PWD/benchmarks/results/agents/session-r-20261213
export WW_IMAGE=white-whale:32cd104
H1T=plan-configurator-state-tools,plan-fastapi-review-tools
H2T=plan-rust-async-tools,plan-dashboard-spec-tools
steps() { # steps ARM: the common order after ud1 / udx1
    local a=$1
    printf '%s\n' "STEP=ud2 ARM=$a" "STEP=ud2 ARM=$a RESEND=drop-reasoning RUN=udx2" \
        "STEP=ud1 ARM=$a TASKS=$H1T RUN=udp1" "STEP=ud2 ARM=$a TASKS=$H2T RUN=udp2" \
        "STEP=ud1 ARM=$a TASKS=$H1T HISTORY=0 RUN=udp1h0" "STEP=ud2 ARM=$a TASKS=$H2T HISTORY=0 RUN=udp2h0" \
        "STEP=udt1a ARM=$a" "STEP=udt1b ARM=$a" "STEP=udt2a ARM=$a" "STEP=udt2b ARM=$a" \
        "STEP=udt1a ARM=$a TASKS=$H1T RUN=udpt1a" "STEP=udt2b ARM=$a TASKS=$H2T RUN=udpt2b" \
        "STEP=udm1 ARM=$a SEED=4242" "STEP=udm1s ARM=$a SEED=4243" "STEP=udc6 ARM=$a TASKS=plan-configurator-state"
}
run_queue() { # run_queue NAME POLLTAG ARGS...
    local name=$1 tag=$2; shift 2
    rm -f "$S/STOPPOLL-$tag"
    python3 -I "$S/poll_requests.py" "$S/requests-$tag.jsonl" "$S/STOPPOLL-$tag" &
    env -u SHELLOPTS bash "$S/queue.sh" "$name" "$@" > "$S/queue-$name.log" 2>&1; local rc=$?
    touch "$S/STOPPOLL-$tag"; wait
    return $rc
}
if [ "${SKIP_E:-0}" != 1 ]; then
    mapfile -t E < <(steps E)
    run_queue E2 E "${E[@]}" "QMT E" "QMT2 E" || { echo "E2 failed"; exit 1; }
fi
mapfile -t W < <(steps W)
run_queue W W "STEP=boot ARM=W" "STEP=ud1 ARM=W" "STEP=ud1 ARM=W RESEND=drop-reasoning RUN=udx1" "${W[@]}" || { echo "W failed"; exit 1; }
echo "phase B done $(date -Is)"
