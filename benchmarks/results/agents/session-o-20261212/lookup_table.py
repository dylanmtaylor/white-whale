#!/usr/bin/env python3
"""usage: lookup_table.py <runs dir>: session O step 2 table. Per run (halves A + B combined per arm and seed for
planning): decode tok/s (output tokens / decode seconds summed over the halves), tokens per step, step ms
(= tokens per step / tok/s), learned and lookup rounds, proposed and accepted per round (server log), and the
delta against the mean of the two neighbouring controls."""
import json, pathlib, re, sys
D = pathlib.Path(sys.argv[1])
def load(p):
    L = [json.loads(x) for x in open(p) if x.strip()]
    s = [x for x in L if x.get("summary")]
    return s[-1] if s else None
rows = {}
for p in sorted(D.glob("*.jsonl")):
    m = re.match(r"(t1-[AB]|d1|g-plan1)-(.*)\.jsonl", p.name)
    if not m:
        continue
    s = load(p)
    if s is None:
        continue
    tok = s.get("output_tokens") or 0
    tps = s.get("decode_tok_s") or 0
    dec = tok / tps if tps else 0
    spec = s.get("spec") or {}
    steps = s.get("batch_steps") or 0
    key = m.group(2) if m.group(1).startswith("t1") else m.group(1) + "-" + m.group(2)
    r = rows.setdefault(key, dict(tok=0, dec=0., steps=0, lr=0, lp=0, la=0, kr=0, kp=0, ka=0, parts=[], sha=[]))
    r["tok"] += tok; r["dec"] += dec; r["steps"] += steps
    le, lo = spec.get("learned") or {}, spec.get("lookup") or {}
    r["lr"] += le.get("rounds", 0); r["lp"] += le.get("proposed", 0); r["la"] += le.get("accepted", 0)
    r["kr"] += lo.get("rounds", 0); r["kp"] += lo.get("proposed", 0); r["ka"] += lo.get("accepted", 0)
    r["parts"].append(m.group(1)); r["sha"].append((s.get("sha256") or "")[:12])
def order(k):
    m = re.match(r"s(\d+)-(\d+)-", k)
    return (0, int(m.group(1)), int(m.group(2))) if m else (1, k, 0)
keys = sorted(rows, key=order)
out = []
print(f"{'run':24s} {'tok/s':>7s} {'tok/st':>6s} {'step ms':>7s} {'learned r':>9s} {'acc/prop':>11s} {'lookup r':>8s} {'lk share':>8s} {'lk prop/r':>9s} {'lk acc/r':>8s}  parts")
for k in keys:
    r = rows[k]
    ts = r["tok"] / r["dec"] if r["dec"] else 0
    tpst = r["tok"] / r["steps"] if r["steps"] else 0
    r["ts"] = ts; r["tpst"] = tpst; r["ms"] = 1000 * tpst / ts if ts else 0
    sh = r["kr"] / (r["kr"] + r["lr"]) if r["kr"] + r["lr"] else 0
    print(f"{k:24s} {ts:7.2f} {tpst:6.3f} {r['ms']:7.2f} {r['lr']:9d} {r['la'] / max(r['lr'], 1):5.2f}/{r['lp'] / max(r['lr'], 1):5.2f} {r['kr']:8d} {100 * sh:7.2f}% "
          f"{r['kp'] / max(r['kr'], 1):9.1f} {r['ka'] / max(r['kr'], 1):8.1f}  {'+'.join(r['parts'])}")
# deltas against the neighbouring controls (same seed / set)
print("\nDelta tok/s against the mean of the bracket's two controls (first and last C of the group):")
groups = {}
for k in keys:
    g = re.match(r"(s\d+)-|(d1-code)-|(g-plan1)-", k)
    if g:
        groups.setdefault(g.group(0), []).append(k)
for g, ks in groups.items():
    cs = [k for k in ks if k.endswith("-C")]
    if len(cs) < 2:
        continue
    c0, c1 = rows[cs[0]]["ts"], rows[cs[-1]]["ts"]
    cm = (c0 + c1) / 2
    print(f"  {g}: controls {c0:.2f} / {c1:.2f} (spread {100 * (c1 - c0) / cm:+.2f} %)")
    for k in ks:
        if not k.endswith("-C"):
            ts = rows[k]["ts"]
            print(f"    {k:22s} {ts:7.2f}  vs first {100 * (ts / c0 - 1):+6.2f} %  vs last {100 * (ts / c1 - 1):+6.2f} %  vs mean {100 * (ts / cm - 1):+6.2f} %")
