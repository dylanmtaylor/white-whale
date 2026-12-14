#!/usr/bin/env python3
"""usage: rd_cost.py: session AD resident-dispatch cost per host-served route. Per arm (halves A + B, RB/runs) and per
harness phase (RB/A against RB/C1, RB/C2): step ms, resident_dispatch miss routes / miss layers / promotions per step,
and the extra ms per host-served route against the control."""
import json, pathlib, re
S = pathlib.Path(__file__).resolve().parent
RB = S / "RB"


def L(p):
    return json.load(open(p))


def dm(a, b, k):
    return (b.get("decode_moe") or {}).get(k, 0) - (a.get("decode_moe") or {}).get(k, 0)


rows = {}
for p in sorted((RB / "runs").glob("t1-[AB]-s*.jsonl")):
    m = re.match(r"t1-([AB])-s(\d+)-(\d+)-(\w+)\.jsonl", p.name)
    s = [json.loads(x) for x in open(p) if x.strip().startswith("{") and '"summary"' in x]
    if not m or not s:
        continue
    s = s[-1]
    a, b = L(RB / "runs" / f"metrics-{p.stem}-before.json"), L(RB / "runs" / f"metrics-{p.stem}-after.json")
    r = rows.setdefault((m.group(2), int(m.group(3)), m.group(4)), dict(tok=0, dec=0., steps=0, routes=0, layers=0, prom=0, mlayers=0))
    tok, tps = s.get("output_tokens") or 0, s.get("decode_tok_s") or 0
    r["tok"] += tok; r["dec"] += tok / tps if tps else 0; r["steps"] += s.get("batch_steps") or 0
    r["routes"] += dm(a, b, "resident_dispatch_miss_routes"); r["mlayers"] += dm(a, b, "resident_dispatch_miss_layers")
    r["layers"] += dm(a, b, "resident_dispatch_layers"); r["prom"] += dm(a, b, "resident_dispatch_promotions")
print("| Seed | # | Arm | Step ms | Δ ms vs control avg | Host-served routes / step | Miss layers / step | Promotions / step | Δ ms per route |")
print("|---|---:|---|---:|---:|---:|---:|---:|---:|")
for seed in sorted({k[0] for k in rows}):
    cs = [r for k, r in rows.items() if k[0] == seed and k[2] == "C"]
    cms = sum(1000 * c["dec"] / c["steps"] for c in cs) / len(cs) if cs else 0
    for k in sorted(k for k in rows if k[0] == seed):
        r = rows[k]; ms = 1000 * r["dec"] / r["steps"]; st = r["steps"]
        rps = r["routes"] / st
        per = (ms - cms) / rps if rps > 0.01 else None
        print(f"| {seed} | {k[1]} | {k[2]} | {ms:.3f} | {ms - cms:+.3f} | {rps:.2f} | {r['mlayers'] / st:.2f} | {r['prom'] / st:.2f} | {'' if per is None else f'{per:.2f}'} |")
print()
print("| Harness phase | C1 | A (dispatch) | C2 | Δ (A − control avg) | Host-served routes / step | Δ ms per route |")
print("|---|---:|---:|---:|---:|---:|---:|")
ph_val = {}
for line in open(RB / "runner.log"):
    m = re.search(r"arm (\w+): generation", line)
    if m:
        arm = m.group(1); continue
    m = re.search(r"\s(c6|c1|plan1): [\d.]+ s, hashes \S+, (?:step_ms=([\d.]+)|tok_s=([\d.]+))", line)
    if m:
        ph_val[(arm, m.group(1))] = float(m.group(2) or m.group(3))
for ph in ("c6", "c1", "plan1"):
    prev = L(RB / "A" / "metrics-before.json") if ph == "c6" else L(RB / "A" / f"metrics-{ {'c1': 'c6', 'plan1': 'c1'}[ph]}.json")
    cur = L(RB / "A" / f"metrics-{ph}.json")
    st = cur.get("batch_steps", 0) - prev.get("batch_steps", 0)
    rps = dm(prev, cur, "resident_dispatch_miss_routes") / st
    c1, a, c2 = ph_val[("C1", ph)], ph_val[("A", ph)], ph_val[("C2", ph)]
    if ph == "plan1":  # tok/s -> step ms through tokens per step 3.154 (identical in every arm)
        unit = "tok/s"; c1m, am, c2m = (3154 / x for x in (c1, a, c2))
    else:
        unit = "step ms"; c1m, am, c2m = c1, a, c2
    d = am - (c1m + c2m) / 2
    print(f"| {ph} ({unit}) | {c1} | {a} | {c2} | {d:+.2f} ms per step | {rps:.2f} | {d / rps:.2f} |")
