#!/usr/bin/env python3
"""WW_MOE_STATS `moe pass=` lines -> distinct experts per layer, uploads and H2D bytes per pass, by pass kind and rows.
Usage: moe_rows.py SERVER_LOG [--json OUT]"""
import gzip, json, re, sys
from collections import defaultdict
rx = re.compile(r"moe pass=(\w+) rows=(\d+) routes=(\d+) unique_layer_experts=(\d+) expert_uploads=(\d+) expert_h2d_bytes=(\d+)")
B = [(1, 1), (2, 4), (5, 8), (9, 12), (13, 16), (17, 24), (25, 32), (33, 48), (49, 10**9)]
def bucket(r):
    for a, b in B:
        if a <= r <= b: return f"{a}-{b}" if b < 10**9 else f"{a}+"
agg = defaultdict(lambda: [0, 0, 0, 0, 0])
for line in (gzip.open(sys.argv[1], "rt", errors="replace") if sys.argv[1].endswith(".gz") else open(sys.argv[1], errors="replace")):
    m = rx.search(line)
    if not m: continue
    kind, rows, routes, uniq, up, h2d = m.group(1), *map(int, m.groups()[1:])
    x = agg[(kind, bucket(rows))]; x[0] += 1; x[1] += rows; x[2] += uniq; x[3] += up; x[4] += h2d
out = {}
for (kind, b), (n, rows, uniq, up, h2d) in sorted(agg.items(), key=lambda kv: (kv[0][0], int(kv[0][1].split("-")[0].rstrip("+")))):
    layers = 3 if kind == "draft" else 40
    out.setdefault(kind, {})[b] = dict(passes=n, rows=round(rows / n, 2), distinct_per_layer=round(uniq / n / layers, 2),
                                       uploads_per_pass=round(up / n, 2), h2d_mib_per_pass=round(h2d / n / 2**20, 1))
print(json.dumps(out, indent=1))
if "--json" in sys.argv: json.dump(out, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)
