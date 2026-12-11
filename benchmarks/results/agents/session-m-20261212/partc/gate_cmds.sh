#!/bin/bash
# Cold nsys gate for warm-bracket session partc (generated 2026-12-11T08:26:00-08:00).
# The r75 template files are historical (legacy flag prefix): the copies are converted with tools/env_rename.py.
# Tracing needs a profiled boot per arm, so these do NOT run warm. Reuses the r75 gate flow (r75-20261207:
# arm.sh kind gate, WW_NVTX=1, nsys-light.yml, fresh prefix tier, cold 404k prime, C6/C1/25k light captures).
# One GPU job at a time; session.sh stops production first and restores it at the end.
# Run: env -u SHELLOPTS bash /home/theo/llm/white-whale/benchmarks/results/agents/session-m-20261212/partc/gate_cmds.sh
T=/home/theo/llm/white-whale/benchmarks/results/agents/r75-20261207
G=/home/theo/llm/white-whale/benchmarks/results/agents/partc-gate
N=/tmp/partc-gate
R=/home/theo/llm/white-whale/tools/env_rename.py
set -o pipefail
[ -f "$R" ] || { echo "missing $R: WT=/home/theo/llm/white-whale predates the WW_* env prefix (run that checkout's own gate flow)" >&2; exit 1; }
# a WT with the white-whale compose service (rename note, stage 2) also needs the copies' service names renamed
S=; grep -q '^  white-whale:' /home/theo/llm/white-whale/compose.yml && S=--services
mkdir -p "$G" "$N/nsys" "$N/cores" || exit 1
for f in session.sh arm.sh watchdog.sh check.py nsys-light.yml core-compose.yml analyze_gate.sh cmp_gate.sh; do
    [ -e "$T/$f" ] || { echo "missing $T/$f" >&2; exit 1; }
    sed -e "s#/[^ \"=]*/benchmarks/results/agents/r75-20261207#$G#g" -e "s#/tmp/r75#$N#g" \
        -e "s#/tmp/ds4-r75#/home/theo/llm/white-whale#g" "$T/$f" | python3 -I "$R" $S - > "$G/$f" && [ -s "$G/$f" ] \
        || { echo "converting $T/$f failed" >&2; exit 1; }
done
echo "$(date -Is) gate session start xid=$(journalctl -k -b 2>/dev/null | grep -ci xid)" >> "$G/runner.log"
env -u SHELLOPTS bash "$G/session.sh" \
  GC:gate,WT=/home/theo/llm/white-whale,WW_IMAGE=white-whale:88e507d,WW_STEP_TIMING=1,WW_THINK_STYLE=none,CHECK=--off,CHECK=--arena2 \
  GX2:gate,WT=/home/theo/llm/white-whale,WW_IMAGE=white-whale:88e507d,WW_STEP_TIMING=1,WW_THINK_STYLE=none,WW_FETCH_EARLY=1,CHECK=--off,CHECK=--arena2 \
  GX23:gate,WT=/home/theo/llm/white-whale,WW_IMAGE=white-whale:88e507d,WW_STEP_TIMING=1,WW_THINK_STYLE=none,WW_FETCH_EARLY=1,WW_FETCH_LATE_ONE=1,CHECK=--off,CHECK=--arena2 \
  GCC:gate,WT=/home/theo/llm/white-whale,WW_IMAGE=white-whale:88e507d,WW_STEP_TIMING=1,WW_THINK_STYLE=none,CHECK=--off,CHECK=--arena2

echo "next: env -u SHELLOPTS bash $G/analyze_gate.sh GC GX2 GX23 GCC"
echo "      env -u SHELLOPTS bash $G/cmp_gate.sh GC <arm>   (per arm; GCC is the closing control)"
