#!/usr/bin/env python3
"""usage: s2_table.py <runs dir> [--choose]: session R PDL bracket table (copy of session Q s2_table.py). Per run tag (halves A + B combined per arm):
decode tok/s (output tokens / decode s summed), tokens per step, step ms (= decode s / batch steps), hashes, and the
/metrics spec_sampling counter deltas; deltas against each neighbouring control (first and last C of the group).
--choose prints the N of group 1 (S16/S32/S64) with the lowest step ms against the control mean."""
import json, pathlib, re, sys
D = pathlib.Path(sys.argv[1])
CTRL = sys.argv[sys.argv.index("--ctrl") + 1] if "--ctrl" in sys.argv else "C"


def load(p):
    L = [json.loads(x) for x in open(p) if x.strip()]
    s = [x for x in L if x.get("summary")]
    return s[-1] if s else None


def spec_delta(tag):
    try:
        a = json.load(open(D / f"metrics-{tag}-before.json")).get("spec_sampling") or {}
        b = json.load(open(D / f"metrics-{tag}-after.json")).get("spec_sampling") or {}
    except (OSError, ValueError):
        return {}
    return {k: b[k] - a.get(k, 0) for k in b if isinstance(b[k], (int, float)) and not isinstance(b[k], bool)}


rows = {}
for p in sorted(D.glob("t1-*.jsonl")):
    m = re.match(r"t1-([AB])-(.*)\.jsonl", p.name)
    s = load(p)
    if not m or s is None:
        continue
    key = m.group(2)
    tok = s.get("output_tokens") or 0
    tps = s.get("decode_tok_s") or 0
    r = rows.setdefault(key, dict(tok=0, dec=0., steps=0, halves=[], hashes={}, spec={}))
    r["tok"] += tok; r["dec"] += tok / tps if tps else 0; r["steps"] += s.get("batch_steps") or 0
    r["halves"].append(m.group(1))
    r["hashes"].update({k: v[:12] for k, v in (s.get("hashes") or {}).items()})
    for k, v in spec_delta(p.stem).items():
        r["spec"][k] = r["spec"].get(k, 0) + v
for r in rows.values():
    r["ts"] = r["tok"] / r["dec"] if r["dec"] else 0
    r["tpst"] = r["tok"] / r["steps"] if r["steps"] else 0
    r["ms"] = 1000 * r["dec"] / r["steps"] if r["steps"] else 0


def order(k):
    m = re.match(r"(g\d|s\d+)-s?(\d+)-(\d+)-", k)
    return (m.group(1), int(m.group(2)), int(m.group(3))) if m else (k, 0, 0)


keys = sorted(rows, key=order)
groups = {}
for k in keys:
    g = re.match(r"(g\d-s\d+)-", k)
    if g:
        groups.setdefault(g.group(1), []).append(k)
if "--choose" in sys.argv:
    ks = groups.get("g1-s1000", [])
    cs = [k for k in ks if k.endswith("-C")]
    cm = (rows[cs[0]]["ms"] + rows[cs[-1]]["ms"]) / 2
    best = min((k for k in ks if re.search(r"-S\d+$", k)), key=lambda k: rows[k]["ms"])
    print(re.search(r"-S(\d+)$", best).group(1))
    sys.exit(0)
SK = ("steps", "verify_split_rounds", "host_roundtrips", "device_feed_steps", "device_feed_stalls", "device_feed_eager",
      "proposed", "accepted", "residual_resamples")
print(f"{'run':24s} {'halves':6s} {'tokens':>7s} {'steps':>6s} {'tok/s':>7s} {'tok/st':>6s} {'step ms':>8s}  hashes")
for k in keys:
    r = rows[k]
    print(f"{k:24s} {'+'.join(r['halves']):6s} {r['tok']:7d} {r['steps']:6d} {r['ts']:7.2f} {r['tpst']:6.3f} {r['ms']:8.3f}  "
          + " ".join(f"{t.replace('plan-', '')}={h}" for t, h in sorted(r["hashes"].items())))
print("\nspec_sampling counter deltas:")
for k in keys:
    sp = rows[k]["spec"]
    print(f"  {k:24s} " + " ".join(f"{n}={sp[n]}" for n in SK if n in sp))
print("\nAgainst the opening / closing control of the group (step ms difference, tok/s %):")
for g, ks in groups.items():
    cs = [k for k in ks if k.endswith("-" + CTRL)]
    if len(cs) < 2:
        continue
    c0, c1 = rows[cs[0]], rows[cs[-1]]
    print(f"  {g}: controls {c0['ms']:.3f} / {c1['ms']:.3f} ms, {c0['ts']:.2f} / {c1['ts']:.2f} tok/s "
          f"(spread {c1['ms'] - c0['ms']:+.3f} ms, {100 * (c1['ts'] - c0['ts']) / c0['ts']:+.2f} %)")
    for k in ks:
        if k in cs or k.endswith("-W"):
            continue
        r = rows[k]
        print(f"    {k:22s} {r['ms'] - c0['ms']:+.3f} / {r['ms'] - c1['ms']:+.3f} ms   "
              f"{100 * (r['ts'] / c0['ts'] - 1):+.2f} / {100 * (r['ts'] / c1['ts'] - 1):+.2f} %")
