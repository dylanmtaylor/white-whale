#!/usr/bin/env python3
"""writes.py ARMDIR LABEL...: per task, write_file calls / content KiB / other calls over the task's own assistant
messages (the last `requests` assistant messages of the transcript, requests from the arm's jsonl)."""
import json, sys, os
D = sys.argv[1]
for L in sys.argv[2:]:
    reqs = {}
    for l in open(f"{D}/{L}.jsonl"):
        r = json.loads(l)
        if r.get("project") and "requests" in r and not r.get("summary"): reqs[r["project"]] = r["requests"]
    tot = [0, 0, 0]; parts = []
    for p, n in sorted(reqs.items()):
        ms = [m for m in json.load(open(f"{D}/{L}-tr/{p}.json"))["messages"] if m["role"] == "assistant"][-n:]
        w = kb = other = 0
        for m in ms:
            for c in m.get("tool_calls") or []:
                fn = c["function"]
                if fn["name"] == "write_file":
                    w += 1
                    try: kb += len(json.loads(fn["arguments"]).get("content", "")) / 1024
                    except Exception: pass
                else: other += 1
        tot[0] += w; tot[1] += kb; tot[2] += other
        parts.append(f"{p} {w}w/{kb:.0f}K/{other}o")
    print(f"{L}: writes {tot[0]}, {tot[1]:.0f} KiB, other calls {tot[2]} | " + ", ".join(parts))
