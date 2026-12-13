#!/usr/bin/env python3
"""Session AA protect re-test table (plan burst-order-bracket.md 8.5): per burst boot the prime / C6 hashes, first warm
C6 wave tok/s and its RAM / disk restores, the essays' pass 2 (RAM / disk, last TTFT, hashes vs pass 1), the
own-output next turns (own_attr.py grades) and the own-output user / tool TTFT medians. Uses x_tbl.py and own_attr.py."""
import json, statistics, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import x_tbl, own_attr  # noqa: E402

arms = sys.argv[1:] or ["R1", "P1", "R2", "P2"]
rows = []
for a in arms:
    b, e, o = x_tbl.burst(a), x_tbl.essays(a), x_tbl.own(a)
    if not b:
        continue
    try:
        g = own_attr.attr(a)
        g = g.get("summary", g) if isinstance(g, dict) else g
    except Exception as ex:  # noqa: BLE001
        g = f"error {ex}"
    rows.append(dict(arm=a, prime_ok=b["prime_ok"], c6_ok=b["c6_ok"], w1=round(b["w1_toks"], 1), w1_tier=b["w1_tier"],
                     w2=round(b["w2_toks"], 1), prime_mean=b["prime_mean"],
                     victims_protected=b["evict"].get("victims_protected"), kept_out=b["evict"].get("kept_out"),
                     p2=f"{e['p2_ram']}/{e['p2_disk']}" if e else None, p2_last=e["p2_last"] if e else None,
                     p2_same=e["hashes_equal"] if e else None, own=g,
                     own_ttft=o["ttft_median"] if o else None, own_restores=o and o["own_output"].get("restores_exact")))
for r in rows:
    print(json.dumps(r))
R = [r["w1"] for r in rows if r["arm"].startswith("R")]
P = [r["w1"] for r in rows if r["arm"].startswith("P")]
if R and P:
    print(f"first warm C6 wave: R mean {statistics.mean(R):.1f}, P mean {statistics.mean(P):.1f} "
          f"({100 * (statistics.mean(P) / statistics.mean(R) - 1):+.2f} %); each P vs R mean "
          f"{[round(100 * (p / statistics.mean(R) - 1), 2) for p in P]}")
