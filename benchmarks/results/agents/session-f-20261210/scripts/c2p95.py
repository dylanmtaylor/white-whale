#!/usr/bin/env python3
"""c2p95.py JSONL...: per-client TTFT (mean, p50, p95, max) and decode tok/s for --clients runs."""
import json, sys, statistics as st
def q(t, f): t = sorted(t); return t[min(len(t) - 1, int(round(f * (len(t) - 1))))]
print("| run | client | requests | mean TTFT s | p50 | p95 | max | client decode tok/s | session sha |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---|")
for p in sys.argv[1:]:
    recs = [json.loads(l) for l in open(p) if l.strip()]
    s = [r for r in recs if r.get("summary")][-1]
    by = {}
    for r in recs:
        if r.get("task") and "rows" in r:
            c = r.get("client", 0); by.setdefault(c, {"t": [], "tok": 0, "dec": 0.0})
            by[c]["t"] += [x["ttft_s"] for x in r["rows"]]
            by[c]["tok"] += r.get("output_tokens", 0); by[c]["dec"] += r.get("decode_s", 0)
    allt = []
    for c in sorted(by):
        t = by[c]["t"]; allt += t
        print(f"| {p.split('/')[-2]}/{p.split('/')[-1]} | {c} | {len(t)} | {st.mean(t):.3f} | {q(t,.5):.2f} | {q(t,.95):.2f} | {max(t):.2f} | {by[c]['tok']/by[c]['dec']:.1f} | {s['sha256'][:12]} |")
    print(f"| {p.split('/')[-2]}/{p.split('/')[-1]} | all | {len(allt)} | {st.mean(allt):.3f} | {q(allt,.5):.2f} | {q(allt,.95):.2f} | {max(allt):.2f} | agg {s.get('aggregate_tok_s')} | |")
