#!/bin/bash
# Cold nsys gate for warm-bracket session warm-k3 (generated 2026-12-07T20:13:58-08:00).
# Tracing needs a profiled boot per arm, so these do NOT run warm. Reuses the r75 gate flow (r75-20261207:
# arm.sh kind gate, DS4_NVTX=1, nsys-light.yml, fresh prefix tier, cold 404k prime, C6/C1/25k light captures).
# One GPU job at a time; session.sh stops production first and restores it at the end.
# Run: env -u SHELLOPTS bash /home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r77-20261207/warm-k3/gate_cmds.sh
T=/tmp/ds4-r77/benchmarks/results/agents/r75-20261207
G=/tmp/ds4-r77/benchmarks/results/agents/warm-k3-gate
N=/tmp/warm-k3-gate
mkdir -p "$G" "$N/nsys" "$N/cores" || exit 1
for f in session.sh arm.sh watchdog.sh check.py nsys-light.yml core-compose.yml analyze_gate.sh cmp_gate.sh; do
    [ -e "$T/$f" ] || { echo "missing $T/$f" >&2; exit 1; }
    sed -e "s#/[^ \"=]*/benchmarks/results/agents/r75-20261207#$G#g" -e "s#/tmp/r75#$N#g" \
        -e "s#/tmp/ds4-r75#/tmp/ds4-r77#g" "$T/$f" > "$G/$f"
done
echo "$(date -Is) gate session start xid=$(journalctl -k -b 2>/dev/null | grep -ci xid)" >> "$G/runner.log"
env -u SHELLOPTS bash "$G/session.sh" \
  GC:gate,WT=/tmp/ds4-r77,DS4_IMAGE=ds4-flash-rs:tp2-r77-cand-20261207,DS4_STEP_TIMING=1,CHECK=--off,CHECK=--arena2 \
  GXA:gate,WT=/tmp/ds4-r77,DS4_IMAGE=ds4-flash-rs:tp2-r77-cand-20261207,DS4_STEP_TIMING=1,DS4_INDEX_SCORE_EPILOGUE=2,DS4_HEAD_TOKEN_TILES=8,DS4_STABLE_DOT_WS_R=8,DS4_STABLE_DOT_WS_TB=4,CHECK=--off,CHECK=--arena2 \
  GXB:gate,WT=/tmp/ds4-r77,DS4_IMAGE=ds4-flash-rs:tp2-r77-cand-20261207,DS4_STEP_TIMING=1,DS4_INDEX_SCORE_EPILOGUE=2,DS4_HEAD_TOKEN_TILES=8,DS4_STABLE_DOT_WS_R=8,DS4_STABLE_DOT_WS_TB=4,DS4_FAST_ATTN_V3=1,CHECK=--off,CHECK=--arena2 \
  GXA2:gate,WT=/tmp/ds4-r77,DS4_IMAGE=ds4-flash-rs:tp2-r77-cand-20261207,DS4_STEP_TIMING=1,DS4_INDEX_SCORE_EPILOGUE=2,DS4_HEAD_TOKEN_TILES=8,DS4_STABLE_DOT_WS_R=8,DS4_STABLE_DOT_WS_TB=4,CHECK=--off,CHECK=--arena2 \
  GCC:gate,WT=/tmp/ds4-r77,DS4_IMAGE=ds4-flash-rs:tp2-r77-cand-20261207,DS4_STEP_TIMING=1,CHECK=--off,CHECK=--arena2

echo "next: env -u SHELLOPTS bash $G/analyze_gate.sh GC GXA GXB GXA2 GCC"
echo "      env -u SHELLOPTS bash $G/cmp_gate.sh GC <arm>   (per arm; GCC is the closing control)"
