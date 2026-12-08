#!/bin/bash
# Cold nsys gate for warm-bracket session warm-b (generated 2026-12-08T01:08:47-08:00).
# Tracing needs a profiled boot per arm, so these do NOT run warm. Reuses the r75 gate flow (r75-20261207:
# arm.sh kind gate, DS4_NVTX=1, nsys-light.yml, fresh prefix tier, cold 404k prime, C6/C1/25k light captures).
# One GPU job at a time; session.sh stops production first and restores it at the end.
# r79: GX2 (MIN_ROWS=32) removed: X1 (16) is the warm winner (C6 -0.41 vs -0.21 ms).
# Run: env -u SHELLOPTS bash /home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r79-20261208/warm-b/gate_cmds.sh
T=/tmp/ds4-r79/benchmarks/results/agents/r75-20261207
G=/tmp/ds4-r79/benchmarks/results/agents/warm-b-gate
N=/tmp/warm-b-gate
mkdir -p "$G" "$N/nsys" "$N/cores" || exit 1
for f in session.sh arm.sh watchdog.sh check.py nsys-light.yml core-compose.yml analyze_gate.sh cmp_gate.sh; do
    [ -e "$T/$f" ] || { echo "missing $T/$f" >&2; exit 1; }
    sed -e "s#/[^ \"=]*/benchmarks/results/agents/r75-20261207#$G#g" -e "s#/tmp/r75#$N#g" \
        -e "s#/tmp/ds4-r75#/tmp/ds4-r79#g" "$T/$f" > "$G/$f"
done
echo "$(date -Is) gate session start xid=$(journalctl -k -b 2>/dev/null | grep -ci xid)" >> "$G/runner.log"
env -u SHELLOPTS bash "$G/session.sh" \
  GC:gate,WT=/tmp/ds4-r79,DS4_IMAGE=ds4-flash-rs:tp2-r79-cand-20261208,DS4_STEP_TIMING=1,CHECK=--off,CHECK=--arena2 \
  GX1:gate,WT=/tmp/ds4-r79,DS4_IMAGE=ds4-flash-rs:tp2-r79-cand-20261208,DS4_STEP_TIMING=1,DS4_FAST_ATTN_V3=1,DS4_FAST_ATTN_V3_MIN_ROWS=16,CHECK=--off,CHECK=--arena2 \
  GCC:gate,WT=/tmp/ds4-r79,DS4_IMAGE=ds4-flash-rs:tp2-r79-cand-20261208,DS4_STEP_TIMING=1,CHECK=--off,CHECK=--arena2

echo "next: env -u SHELLOPTS bash $G/analyze_gate.sh GC GX1 GCC"
echo "      env -u SHELLOPTS bash $G/cmp_gate.sh GC <arm>   (per arm; GCC is the closing control)"
