#!/bin/bash
# run2.sh: r71 nsys light-trace gates (kind gate: cold 404k prime, one captured C6 wave, one captured C1 wave), image
# ds4-flash-rs:tp2-r71-cand-20261206: GC = control (production r70 env: the new baseline profile), plus the winning arms
# given in GATE_ARMS (default GX1 = collect push). Captures and SQLite exports in /tmp/r71-nsys (never committed).
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r71-20261206
W=/tmp/ds4-hop-collect; IMG=ds4-flash-rs:tp2-r71-cand-20261206
C="WT=$W,DS4_IMAGE=$IMG,DS4_STEP_TIMING=1"; K="CHECK=--off,CHECK=--fs,CHECK=--arena2,CHECK=--hc,CHECK=--hf,CHECK=--pbr"
HC="DS4_HOP_FUSION=staging,tp,collect"
declare -A SPEC=(
  [GC]="GC:gate,$C,$K,CHECK=--nohfc"
  [GX1]="GX1:gate,$C,$HC,$K,CHECK=--hfc,CHECK=--hfcmode:push"
  [GX4]="GX4:gate,$C,$HC,DS4_HOP_FUSION_ROWS=128,$K,CHECK=--hfc,CHECK=--rows:128"
)
args=(); for a in GC ${GATE_ARMS:-GX1}; do args+=("${SPEC[$a]}"); done
rm -f $O/RUN2-DONE
echo "$(date -Is) gate start xid=$(journalctl -k -b | grep -ci xid) arms=${args[*]%%:*}" >> $O/runner.log
env -u SHELLOPTS bash $O/gate.sh "${args[@]}"
echo "$(date -Is) gate done; xid=$(journalctl -k -b | grep -ci xid) $(docker ps --format '{{.Names}} {{.Image}}' | grep dsv41)" >> $O/runner.log
touch $O/RUN2-DONE
