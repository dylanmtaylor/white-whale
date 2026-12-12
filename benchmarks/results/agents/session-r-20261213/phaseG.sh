#!/bin/bash
# Session R phase G (plan §7 step 8-9): waits for phase B, then the KE identity pick (select from E's ud1 / ud2, cold
# re-send on a fresh KE boot), guards C1 / C6 on E, and STEP=end (production restored, smoke, private tiers deleted).
cd /home/theo/llm/white-whale || exit 2
S=$PWD/benchmarks/results/agents/session-r-20261213
for _ in $(seq 1 120); do grep -q "phase B done" "$S/phaseB.out" 2>/dev/null && break; grep -q "failed" "$S/phaseB.out" 2>/dev/null && { echo "phase B failed"; exit 1; }; sleep 60; done
grep -q "phase B done" "$S/phaseB.out" || { echo "phase B not done after 2 h"; exit 1; }
export WW_IMAGE=white-whale:32cd104
env -u SHELLOPTS bash "$S/queue.sh" G "STEP=select KIND=own-exact SRC=E SRC_STEP=ud1,ud2" \
    "STEP=cold ARM=KE PICK=1 KIND=own-exact" "STEP=guard ARM=E PHASE=c1" "STEP=guard ARM=E PHASE=c6" > "$S/queue-G.log" 2>&1
rc=$?; echo "queue G rc=$rc"
LITELLM_BASE=http://127.0.0.1:4000 LITELLM_MODEL="DeepSeek V4.1 Flash (Rust TP2)" WW_BENCH_OUT=$S STOP_PRODUCTION=1 \
    env -u SHELLOPTS bash benchmarks/harness/turn_ttft.sh STEP=end > "$S/end.log" 2>&1
echo "end rc=$? $(date -Is); production: $(docker ps --format '{{.Names}} {{.Image}}' | grep '^white-whale ')"
