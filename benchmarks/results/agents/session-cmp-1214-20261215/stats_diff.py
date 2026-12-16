#!/usr/bin/env python3
"""usage: stats_diff.py AFTER.json [BEFORE.json] OUT.json  — WW_EXPERT_STATS counts of one workload: AFTER minus
BEFORE (from session pack-1214; draft_misses added for session cmp-1214) (the engine's file holds cumulative decode / prompt routing counts since boot; the stats boot copied a snapshot
after each workload). Without BEFORE, AFTER is copied. Prints the decode / prompt totals."""
import json
import sys

a = json.load(open(sys.argv[1]))
b = json.load(open(sys.argv[2])) if len(sys.argv) == 4 else None
out = dict(a)
for k in ("decode", "prompt", "draft_misses"):
    if k not in a:
        continue
    out[k] = [[x - (b[k][l][e] if b else 0) for e, x in enumerate(row)] for l, row in enumerate(a[k])]
    assert all(v >= 0 for r in out[k] for v in r), f"{k}: negative count (snapshots out of order?)"
out["source"] = f"{sys.argv[1]} minus {sys.argv[2] if b else 'nothing'} (session cmp-1214 stats boot)"
json.dump(out, open(sys.argv[-1], "w"))
print(sys.argv[-1], "decode", sum(map(sum, out["decode"])), "prompt", sum(map(sum, out["prompt"])),
      "draft_misses", sum(map(sum, out.get("draft_misses") or [])))
