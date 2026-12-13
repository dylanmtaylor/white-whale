#!/usr/bin/env python3
"""usage: h_table.py <runs dir>: per-half step ms (decode s / batch steps) of the session AB T = 1 bracket, each arm
against the average of the same half's two controls of the seed."""
import json, pathlib, re, sys
D = pathlib.Path(sys.argv[1])
rows = {}
for p in sorted(D.glob("t1-*.jsonl")):
    m = re.match(r"t1-([AB])-s(\d+)-(\d+)-(\w+)\.jsonl", p.name)
    s = [json.loads(x) for x in open(p) if x.strip().startswith("{")]
    s = [x for x in s if x.get("summary")]
    if not m or not s:
        continue
    s = s[-1]; tok, tps = s.get("output_tokens") or 0, s.get("decode_tok_s") or 0
    rows[(m.group(2), m.group(1), int(m.group(3)), m.group(4))] = 1000 * (tok / tps) / s["batch_steps"] if tps else 0
for seed in sorted({k[0] for k in rows}):
    for h in "AB":
        ks = sorted(k for k in rows if k[0] == seed and k[1] == h)
        cs = [rows[k] for k in ks if k[3] == "C"]
        c = sum(cs) / len(cs) if cs else 0
        print(f"seed {seed} half {h}: controls {' / '.join(f'{x:.3f}' for x in cs)} -> " +
              ", ".join(f"{k[3]} {rows[k]:.3f} ({rows[k] - c:+.3f})" for k in ks))
