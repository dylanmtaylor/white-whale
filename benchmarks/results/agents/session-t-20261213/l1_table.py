#!/usr/bin/env python3
"""Session T L1 table: per boot (A, B, C) the two control arms' C1 404k step ms, C6 forward ms, 25k tok/s, plan1 tok/s
(from bracket.txt), the prime-plan1 hash, and the gate: B (mean of its two arms) within [min, max] of the four A and C arms widened by 0.3 %; also reports whether each B sample is inside."""
import json, pathlib, re, sys
S = pathlib.Path(__file__).parent
tags = sys.argv[1:] or ["L1-A-34713c6", "L1-B-pdl-a9ff8c8", "L1-C-34713c6"]
cols = {"C1 ms": 2, "C6 fwd": 3, "25k t/s": 5, "plan1 t/s": 11}
lower_better = {"C1 ms", "C6 fwd"}
data = {}
for t in tags:
    p = S / t / "bracket.txt"
    if not p.exists():
        continue
    rows = [l.split() for l in p.read_text().splitlines() if re.match(r"C\d+\s", l)]
    ok = all(r[9] == "ok" for r in rows)
    h = json.loads([l for l in open(S / t / "prime-plan1.jsonl") if l.strip()][-1]).get("hashes") or {}
    data[t] = dict(vals={c: [float(r[i]) for r in rows] for c, i in cols.items()}, ok=ok,
                   plan=",".join(f"{k}={v[:12]}" for k, v in sorted(h.items())))
print("| Boot | " + " | ".join(cols) + " | hashes | plan1 prime hash |")
print("|---|" + "---|" * (len(cols) + 2))
for t, d in data.items():
    print(f"| {t} | " + " | ".join(" / ".join(f"{v:.2f}" for v in d["vals"][c]) for c in cols) + f" | {'ok' if d['ok'] else 'FAIL'} | {d['plan']} |")
if len(data) == 3:
    a, b, c = (data[t] for t in tags)
    print()
    allok = True
    for col in cols:
        prod = a["vals"][col] + c["vals"][col]
        lo, hi = min(prod) * 0.997, max(prod) * 1.003
        mean_b = sum(b["vals"][col]) / len(b["vals"][col]); mean_p = sum(prod) / len(prod)
        inside = lo <= mean_b <= hi
        samples = all(lo <= v <= hi for v in b["vals"][col])
        allok &= inside
        print(f"{col}: production range {min(prod):.2f}-{max(prod):.2f} (±0.3 % {lo:.2f}-{hi:.2f}); B {b['vals'][col]} "
              f"mean {mean_b:.2f}, Δ against the production mean {100 * (mean_b / mean_p - 1):+.2f} %: {'pass' if inside else 'FAIL'}"
              f" (each B sample inside: {samples})")
    same = a["plan"] == b["plan"] == c["plan"] and a["ok"] and b["ok"] and c["ok"]
    print(f"hashes equal: {same}; gate: {'PASS' if allok and same else 'FAIL'}")
