#!/bin/bash
# CPU only (~3 min): rebuild the provisional planning-weighted plan and replay the recorded routing counts through
# the expert-cache model for the current plan (cold-local) and the planning-weighted plan, with and without extra
# cache. Output: sim.txt next to this script. Run from the repo root: env -u SHELLOPTS bash <this script>
set -eu
D=benchmarks/results/agents/planning-cold-plan-20261213
R=benchmarks/results/agents
P=$R/session-q-20261212/S4stats/runs/expert-stats.json      # planning T = 1, halves A + B, seed 1000 (session Q)
C=$R/e0-e2-20261205/nov29-coding-expert-stats.json           # the coding stats plans/cold-local.json was built from
S=(python3 tools/expert_cache_sim.py)
{
echo "# make_plan: cold-local reproduction"
python3 tools/make_plan.py "$C" 4900 --out /tmp/cold-local-rebuilt.json --report "$P"
cmp <(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["cold"])' /tmp/cold-local-rebuilt.json) \
    <(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["cold"])' plans/cold-local.json) \
    && echo "identical to plans/cold-local.json"
echo
echo "# make_plan: planning-weighted, coding:1 + planning:1, 4900 cold"
python3 tools/make_plan.py "$C:1" "$P:1" 4900 --out plans/cold-planning.json
for w in 0.5 2 4; do python3 tools/make_plan.py "$C:1" "$P:$w" 4900 --out /tmp/cold-planning-w$w.json > /dev/null; done
PLANS=(--plan local=plans/cold-local.json --plan planning=plans/cold-planning.json)
for seed in 1 2; do
  for rows in 2.85 3.4; do
    echo
    echo "# planning after a coding warm-up, rows $rows, seed $seed"
    "${S[@]}" "${PLANS[@]}" --phase "$C:2000" --phase "$P:4000" --rows $rows --seed $seed
  done
done
for d in 288 192 0; do
  echo
  echo "# planning, drafter slots $d (instead of 384), rows 2.85"
  "${S[@]}" "${PLANS[@]}" --phase "$C:2000" --phase "$P:4000" --rows 2.85 --draft-slots $d
done
echo
echo "# planning weight sweep, rows 2.85"
"${S[@]}" --plan local=plans/cold-local.json --plan w0.5=/tmp/cold-planning-w0.5.json --plan w2=/tmp/cold-planning-w2.json \
    --plan w4=/tmp/cold-planning-w4.json --phase "$C:2000" --phase "$P:4000" --rows 2.85
echo
echo "# coding after planning (the cost of g1 on the coding fixture), rows 2.85"
"${S[@]}" "${PLANS[@]}" --phase "$P:2000" --phase "$C:4000" --rows 2.85
for x in 1 2 4 8 16; do
  echo
  echo "# g2: +$x GiB per device, planning after coding, rows 2.85"
  "${S[@]}" "${PLANS[@]}" --phase "$C:2000" --phase "$P:4000" --rows 2.85 --extra-gib $x
done
} > "$D/sim.txt" 2>&1
cat "$D/sim.txt"
