#!/usr/bin/env python3
"""readab.py A_DIR B_DIR TASK...: first task reply of each transcript (first diverging message), first 300 words."""
import json, sys, re
a, b = sys.argv[1], sys.argv[2]
for t in sys.argv[3:]:
    ma, mb = json.load(open(f"{a}/{t}.json"))["messages"], json.load(open(f"{b}/{t}.json"))["messages"]
    i = next(i for i, (x, y) in enumerate(zip(ma, mb)) if x != y)
    for lab, m in (("A", ma[i]), ("B", mb[i])):
        r, c = m.get("reasoning_content") or "", m.get("content") or ""
        w = r.split()
        print(f"### {t} {lab} msg {i} ({len(w)} reasoning words, {len(c.split())} content words)")
        print(" ".join(w[:300])); print()
