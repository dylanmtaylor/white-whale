#!/usr/bin/env python3
"""usage: u_table.py <runs dir>: session U planning C1 T = 1 table. Per arm (halves A + B combined): decode tok/s
(output tokens / summed decode s), tokens per step, step ms (decode s / batch steps), text hashes, PDL launches per
decode step in the arm (/metrics pdl_launches delta / pdl_steps delta) and pdl_refused delta; each P against the
average of its two neighbouring controls."""
import json, pathlib, re, sys
D = pathlib.Path(sys.argv[1])


def last(p):
    s = [json.loads(x) for x in open(p) if x.strip()]
    s = [x for x in s if x.get("summary")]
    return s[-1] if s else None


def met(tag, when):
    try:
        return json.load(open(D / f"metrics-{tag}-{when}.json"))
    except (OSError, ValueError):
        return {}


rows = {}
for p in sorted(D.glob("t1-*.jsonl")):
    m = re.match(r"t1-([AB])-(s\d+)-(\d+)-(\w)\.jsonl", p.name)
    s = last(p)
    if not m or not s:
        continue
    key = (m.group(2), int(m.group(3)), m.group(4))
    r = rows.setdefault(key, dict(tok=0, dec=0., steps=0, hashes={}, launches=0, psteps=0, refused=0, halves=""))
    tok, tps = s.get("output_tokens") or 0, s.get("decode_tok_s") or 0
    r["tok"] += tok; r["dec"] += tok / tps if tps else 0; r["steps"] += s.get("batch_steps") or 0
    r["halves"] += m.group(1)
    r["hashes"].update({k: v[:12] for k, v in (s.get("hashes") or {}).items()})
    a, b = met(p.stem, "before"), met(p.stem, "after")
    for f, k in (("pdl_launches", "launches"), ("pdl_steps", "psteps"), ("pdl_refused", "refused")):
        r[k] += (b.get(f) or 0) - (a.get(f) or 0)
for r in rows.values():
    r["ts"] = r["tok"] / r["dec"] if r["dec"] else 0
    r["ms"] = 1000 * r["dec"] / r["steps"] if r["steps"] else 0
    r["tpst"] = r["tok"] / r["steps"] if r["steps"] else 0
out = {}
for seed in sorted({k[0] for k in rows}):
    ks = sorted(k for k in rows if k[0] == seed)
    print(f"\n### seed {seed[1:]}\n")
    print("| Arm | Halves | tok/s | Tokens/step | Step ms | Δ vs control average | PDL launches/step | refused | Text |")
    print("|---|---|---:|---:|---:|---|---:|---:|---|")
    ref = None
    for k in ks:
        r = rows[k]
        h = " ".join(r["hashes"][t] for t in sorted(r["hashes"]))
        if k[1] > 0:
            ref = ref or h
        same = "W" if k[1] == 0 else ("=" if h == ref else "DIFF")
        d = ""
        if k[2] == "P":
            nb = [rows.get((seed, k[1] - 1, "C")), rows.get((seed, k[1] + 1, "C"))]
            if all(nb):
                cts = sum(n["ts"] for n in nb) / 2; cms = sum(n["ms"] for n in nb) / 2
                d = f"{100 * (r['ts'] / cts - 1):+.2f} % / {r['ms'] - cms:+.3f} ms"
                out.setdefault(seed, []).append(dict(arm=k[1], pct=100 * (r["ts"] / cts - 1), dms=r["ms"] - cms,
                    vs_each=[100 * (r["ts"] / n["ts"] - 1) for n in nb]))
        lps = r["launches"] / r["psteps"] if r["psteps"] else 0
        print(f"| {k[1]} {k[2]} | {r['halves']} | {r['ts']:.2f} | {r['tpst']:.3f} | {r['ms']:.3f} | {d} | {lps:.0f} | {r['refused']} | {same} |")
    print(f"\ntext ({seed}): {ref}; tokens {rows[ks[-1]]['tok']}, steps {rows[ks[-1]]['steps']}")
    cs = [rows[k] for k in ks if k[2] == "C" and k[1] > 0]; ps = [rows[k] for k in ks if k[2] == "P"]
    if cs and ps:
        c = sum(x["ts"] for x in cs) / len(cs); p = sum(x["ts"] for x in ps) / len(ps)
        print(f"all P mean {p:.2f} vs all C mean {c:.2f}: {100 * (p / c - 1):+.2f} %")
print("\n" + json.dumps(out, indent=1))
