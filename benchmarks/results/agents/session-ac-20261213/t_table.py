#!/usr/bin/env python3
"""usage: t_table.py <runs dir> [<control runs dir>]: session AC planning C1 T = 1 tables (halves A + B combined per arm).
Per arm: decode tok/s (output tokens / summed decode s), tokens per step, step ms (decode s / batch steps), text hashes,
spec_sampling deltas, expert_cache misses per batch step (/metrics deltas), decode_moe fetch_split_layers per step.
Lever arms (not C / W) against the average of the seed's controls and against the controls interpolated linearly by run
position. With a control runs dir (boot B): each arm against that dir's control average at the same seed."""
import json, pathlib, re, sys
SPEC = ("steps", "proposed", "accepted")


def lines(p):
    return [json.loads(x) for x in open(p) if x.strip().startswith("{")]


def met(d, tag, when):
    try:
        return json.load(open(d / f"metrics-{tag}-{when}.json"))
    except (OSError, ValueError):
        return {}


def load(d):
    rows = {}
    for p in sorted(d.glob("t1-*.jsonl")):
        m = re.match(r"t1-([AB])-s(\d+)-(\d+)-(\w+)\.jsonl", p.name)
        s = [x for x in lines(p) if x.get("summary")]
        if not m or not s:
            continue
        s = s[-1]
        key = (m.group(2), int(m.group(3)), m.group(4))
        r = rows.setdefault(key, dict(tok=0, dec=0., steps=0, msteps=0, miss=0, fsl=0, hashes={}, spec={k: 0 for k in SPEC}, halves=""))
        tok, tps = s.get("output_tokens") or 0, s.get("decode_tok_s") or 0
        r["tok"] += tok; r["dec"] += tok / tps if tps else 0; r["steps"] += s.get("batch_steps") or 0
        r["halves"] += m.group(1)
        r["hashes"].update({k: v[:12] for k, v in (s.get("hashes") or {}).items()})
        a, b = met(d, p.stem, "before"), met(d, p.stem, "after")
        r["msteps"] += (b.get("batch_steps") or 0) - (a.get("batch_steps") or 0)
        r["miss"] += (b.get("expert_cache") or {}).get("misses", 0) - (a.get("expert_cache") or {}).get("misses", 0)
        r["fsl"] += (b.get("decode_moe") or {}).get("fetch_split_layers", 0) - (a.get("decode_moe") or {}).get("fetch_split_layers", 0)
        for k in SPEC:
            r["spec"][k] += (b.get("spec_sampling") or {}).get(k, 0) - (a.get("spec_sampling") or {}).get(k, 0)
    for r in rows.values():
        r["ts"] = r["tok"] / r["dec"] if r["dec"] else 0
        r["ms"] = 1000 * r["dec"] / r["steps"] if r["steps"] else 0
        r["tpst"] = r["tok"] / r["steps"] if r["steps"] else 0
        r["mps"] = r["miss"] / r["msteps"] if r["msteps"] else 0
        r["fps"] = r["fsl"] / r["msteps"] if r["msteps"] else 0
    return rows


D = pathlib.Path(sys.argv[1])
REF = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else None
rows = load(D)
ref = load(REF) if REF else {}
out = {}
for seed in sorted({k[0] for k in rows}):
    ks = sorted(k for k in rows if k[0] == seed)
    src = ref if REF else rows
    cks = sorted(k for k in src if k[0] == seed and k[2] == "C")
    cs = [src[k] for k in cks]
    cms = sum(c["ms"] for c in cs) / len(cs) if cs else 0
    cts = sum(c["ts"] for c in cs) / len(cs) if cs else 0
    cmps = sum(c["mps"] for c in cs) / len(cs) if cs else 0
    ch = " ".join(cs[0]["hashes"][t] for t in sorted(cs[0]["hashes"])) if cs else None
    print(f"\n### seed {seed} (control{' (' + str(REF) + ')' if REF else ''} average {cms:.3f} ms, {cts:.2f} tok/s, "
          f"{cmps:.3f} misses/step; controls {' / '.join(f'{c['ms']:.3f}' for c in cs)})\n")
    print("| # | Arm | Halves | tok/s | Tokens/step | Step ms | Δ ms vs control avg | Δ ms vs interpolated | Δ tok/s | misses/step | Δ misses | fetch-split layers/step | spec steps / proposed / accepted | Text |")
    print("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
    for k in ks:
        r = rows[k]
        h = " ".join(r["hashes"][t] for t in sorted(r["hashes"]))
        d = r["ms"] - cms
        interp = ""
        if not REF and k[2] not in ("C", "W") and len(cks) >= 2:
            before = [c for c in cks if c[1] < k[1]]; after = [c for c in cks if c[1] > k[1]]
            if before and after:
                c0, c1 = before[-1], after[0]
                f = (k[1] - c0[1]) / (c1[1] - c0[1])
                iv = rows[c0]["ms"] + f * (rows[c1]["ms"] - rows[c0]["ms"])
                interp = f"{r['ms'] - iv:+.3f}"
        dm = 100 * (r["mps"] / cmps - 1) if cmps else 0
        if k[2] not in ("C", "W"):
            out.setdefault(seed, {})[f"{k[1]}-{k[2]}"] = dict(dms=round(d, 4), interp=interp, pct=round(100 * (r["ts"] / cts - 1), 2),
                                                             mps=round(r["mps"], 3), dmiss_pct=round(dm, 1), text_eq_control=h == ch)
        print(f"| {k[1]} | {k[2]} | {r['halves']} | {r['ts']:.2f} | {r['tpst']:.3f} | {r['ms']:.3f} | {d:+.3f} | {interp} | "
              f"{100 * (r['ts'] / cts - 1):+.2f} % | {r['mps']:.3f} | {dm:+.1f} % | {r['fps']:.3f} | "
              f"{r['spec']['steps']} / {r['spec']['proposed']} / {r['spec']['accepted']} | {'= control' if h == ch else h} |")
    print(f"\ncontrol text ({seed}): {ch}")
print("\n" + json.dumps(out, indent=1))
