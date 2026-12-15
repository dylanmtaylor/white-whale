#!/bin/bash
# CPU only: build plans/cold-planning-1214.json from the 1214 stats boot (ST) with the g1 recipe (coding x 1 + planning
# seed 1000 x 0.5 + planning seed 20261210 x 0.5, 4,900 cold; docs/notes/planning-gap-round2-2026-12-13.md, g1), then
# score it, plans/cold-agent30-1214.json (the 1214 recipe's plan) and the 1017-ranked plans/cold-planning.json (the
# production default) with tools/expert_cache_sim.py on the 1214 counts. Run from the repo root. Output: plans_sim.txt.
set -eu
R=benchmarks/results/agents/session-pack-1214-20261214/ST/runs
C=$R/coding.json; P1=$R/planning-s1000.json; P2=$R/planning-s20261210.json; A=$R/app.json
SIM=(python3 tools/expert_cache_sim.py)
PLANS=(--plan p1214=plans/cold-planning-1214.json --plan agent30=plans/cold-agent30-1214.json --plan p1017=plans/cold-planning.json --plan local1017=plans/cold-local.json)
{
echo "# make_plan: g1 recipe on the 1214 counts (coding x1 + planning x0.5 + planning x0.5, 4900 cold)"
python3 tools/make_plan.py "$C:1" "$P1:0.5" "$P2:0.5" 4900 --out plans/cold-planning-1214.json --report "$A"
echo
echo "# cold shares of each 1214 workload on every plan (make_plan --report on a throwaway rebuild)"
for p in plans/cold-agent30-1214.json plans/cold-planning.json plans/cold-local.json; do
    echo "## $p"
    python3 - "$p" "$C" "$P1" "$P2" "$A" <<'PY'
import json, sys
sys.path.insert(0, "tools"); import make_plan
cold = {(int(l), e) for l, es in json.load(open(sys.argv[1]))["cold"].items() for e in es}
print("cold experts", len(cold))
for f in sys.argv[2:]:
    s = make_plan.load_stats(f)
    for k in ("decode", "prompt"):
        tot = sum(map(sum, s[k])); c = sum(s[k][l][e] for l, e in cold)
        print(f"  {f.rsplit('/',1)[-1]:<28} {k:<6} cold share {100*c/tot:6.2f} % of {tot:.4g}")
PY
done
for rows in 2.85 3.4; do
  for seed in 1 2; do
    echo; echo "# planning s1000 after a coding warm-up, rows $rows, seed $seed"
    "${SIM[@]}" "${PLANS[@]}" --phase "$C:2000" --phase "$P1:4000" --rows $rows --seed $seed --draft-slots 288
    echo; echo "# planning s20261210 after a coding warm-up, rows $rows, seed $seed"
    "${SIM[@]}" "${PLANS[@]}" --phase "$C:2000" --phase "$P2:4000" --rows $rows --seed $seed --draft-slots 288
  done
done
echo; echo "# coding after planning (the cost on the coding fixture), rows 2.85"
"${SIM[@]}" "${PLANS[@]}" --phase "$P1:2000" --phase "$C:4000" --rows 2.85 --draft-slots 288
echo; echo "# app-building fixture after coding, rows 2.85"
"${SIM[@]}" "${PLANS[@]}" --phase "$C:2000" --phase "$A:4000" --rows 2.85 --draft-slots 288
} > benchmarks/results/agents/session-pack-1214-20261214/plans_sim.txt 2>&1
cat benchmarks/results/agents/session-pack-1214-20261214/plans_sim.txt
