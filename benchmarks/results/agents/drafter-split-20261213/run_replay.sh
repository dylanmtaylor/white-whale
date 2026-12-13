# Drafter dense-split study (docs/notes/planning-gap-round2-2026-12-13.md section 11): CPU only.
# Inputs: session Z's NT2 capture (benchmarks/results/agents/session-z-20261213/trace/NT2.sqlite, not in git).
# usage: env -u SHELLOPTS bash run_replay.sh <NT2.sqlite>
set -u
S=$1
H=$(cd "$(dirname "$0")" && pwd)
A=$H/../../../harness/analysis
nice -n 10 python3 -I "$A/nsys_drafter_forward.py" "$S" --seq > "$H/NT2.drafter_forward.txt" 2>&1
# Unsplit dense projections of the drafter on device 1 (mx_project grids): wq_a 20x2x26, wkv 8x2x64,
# wo_a 128x2x4, shared w1/w3 36x2x15, shared w2 80x2x7.
DENSE='^mx_project (20x2x26|8x2x64|128x2x4|36x2x15|80x2x7)$'
for g in 0.825 0.92; do
  {
    echo "== GPU_SCALE $g: untraced"
    nice -n 10 python3 -I "$A/nsys_host_replay.py" "$S" --scenario untraced GPU_SCALE=$g
    echo "== ceiling: every unsplit dense projection halved, no hop cost"
    nice -n 10 python3 -I "$A/nsys_host_replay.py" "$S" --scenario W GPU_SCALE=$g "DW_RE=$DENSE" DW_SCALE=0.5 DW_ADD_US=0
    echo "== the same with the wo_b split's measured hop cost per split (push 7.9 + poll 3.8 + merge 0.8 + idle 1.3 = 13.8 us)"
    nice -n 10 python3 -I "$A/nsys_host_replay.py" "$S" --scenario W GPU_SCALE=$g "DW_RE=$DENSE" DW_SCALE=0.5 DW_ADD_US=13.8
    echo "== only wo_a and the shared expert (the three largest), wo_b hop cost"
    nice -n 10 python3 -I "$A/nsys_host_replay.py" "$S" --scenario W GPU_SCALE=$g "DW_RE=^mx_project (128x2x4|36x2x15|80x2x7)$" DW_SCALE=0.5 DW_ADD_US=13.8
    echo "== reopen candidate, ceiling: drafter attention core halved (head-parallel), no hop cost"
    nice -n 10 python3 -I "$A/nsys_host_replay.py" "$S" --scenario W GPU_SCALE=$g 'DW_RE=^attend ' DW_SCALE=0.5 DW_ADD_US=0
  } > "$H/NT2.replay-W-g$g.txt" 2>&1
done
echo done
