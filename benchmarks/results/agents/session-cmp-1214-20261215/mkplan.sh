#!/bin/bash
# Part 1 step 3 (CPU): plans/cold-planning-1214-draft.json = plans/cold-planning-1214.json (cold lists verbatim) plus a
# draft list of the 128 most-missed drafter experts (--draft-budget-mib 1626) from the stats boot ST: C6 404k coding
# weight 1, C1 404k 0.5, planning T = 1 seed bases 1000 / 20261210 0.5 each (the note's recipe plus C1).
S=$(cd "$(dirname "$0")" && pwd); R=$S/ST/runs
cd /tmp/ww-cmp || exit 2
python3 -I tools/make_plan.py --base plans/cold-planning-1214.json "$R/c6.json:1" "$R/c1.json:0.5" \
    "$R/planning-s1000.json:0.5" "$R/planning-s20261210.json:0.5" --draft-budget-mib 1626 \
    --out plans/cold-planning-1214-draft.json > "$S/mkplan.txt" 2>&1; rc=$?
echo "$(date -Is) mkplan rc=$rc: $(tr '\n' '|' < "$S/mkplan.txt" | cut -c1-900)" >> "$S/run.log"
[ $rc = 0 ] && python3 -I - <<'PY' >> "$S/run.log" 2>&1
import json
a = json.load(open("plans/cold-planning-1214.json")); b = json.load(open("plans/cold-planning-1214-draft.json"))
print("mkplan check: cold lists equal:", a["cold"] == b["cold"], "draft experts:", sum(len(v) for v in b.get("draft", {}).values()),
      "per stage:", {k: len(v) for k, v in b.get("draft", {}).items()})
PY
exit $rc
