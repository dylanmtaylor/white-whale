"""Paired per-request TTFT of the own-output runs (greedy: the same requests in every arm), keyed (client, turn,
request); prints per-request rows and the per-class mean difference B - A."""
import json, statistics, sys
from pathlib import Path
S = Path(__file__).resolve().parent


def rows(arm):
    out = {}
    for l in open(S / arm / "runs" / "own.jsonl"):
        if l.startswith("{"):
            r = json.loads(l)
            for x in r.get("rows") or []:
                out[(r["client"], x["turn"], x["request"])] = x
    return out


a, b = rows(sys.argv[1]), rows(sys.argv[2])
d = {}
for k in sorted(set(a) & set(b)):
    if a[k]["class"] == "first":
        continue
    same = a[k]["prompt_tokens"] == b[k]["prompt_tokens"] and a[k].get("sha256") == b[k].get("sha256")
    d.setdefault(a[k]["class"], []).append(b[k]["ttft_s"] - a[k]["ttft_s"])
    if "-v" in sys.argv:
        print(k, a[k]["class"], a[k]["prompt_tokens"], round(a[k]["ttft_s"], 2), round(b[k]["ttft_s"], 2), "same" if same else "DIFF")
print(sys.argv[1], sys.argv[2], {c: (len(v), round(statistics.mean(v), 2), round(statistics.median(v), 2)) for c, v in d.items()},
      "unmatched", len(set(a) ^ set(b)))
