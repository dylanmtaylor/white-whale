#!/usr/bin/env python3
"""usage: f_table.py <runs dir>: session AB decode-fuse bracket (plan decode-fuse.md step 4). Per arm (halves A + B
combined): decode tok/s (output tokens / summed decode s), tokens per step, step ms (decode s / batch steps), text
hashes (G2), spec_sampling deltas (steps, proposed, accepted: G2), decode_fuse launch deltas per fused step and the
declines (G3), hop_fusion timeouts / order violations (G4). Each lever arm against the average of the seed's two
controls (W excluded). Then the code-edit arms (ed-*) and the confirmation arms (cf-*) when present."""
import json, pathlib, re, sys
D = pathlib.Path(sys.argv[1])
SPEC = ("steps", "proposed", "accepted", "residual_resamples")
FUSE = ("decode_fuse_steps", "decode_fuse_prep_launches", "decode_fuse_hop_launches", "decode_fuse_entry_launches",
        "decode_fuse_declined_capture", "decode_fuse_declined_grid", "decode_fuse_declined_path")
HOP = ("hop_fusion_timeouts", "hop_fusion_order_violations")


def lines(p):
    return [json.loads(x) for x in open(p) if x.strip().startswith("{")]


def last(p):
    s = [x for x in lines(p) if x.get("summary")]
    return s[-1] if s else None


def met(tag, when):
    try:
        return json.load(open(D / f"metrics-{tag}-{when}.json"))
    except (OSError, ValueError):
        return {}


def delta(tag, keys, sub=None):
    a, b = met(tag, "before"), met(tag, "after")
    if sub:
        a, b = a.get(sub) or {}, b.get(sub) or {}
    return {k: (b.get(k) or 0) - (a.get(k) or 0) for k in keys}


rows = {}
for p in sorted(D.glob("t1-*.jsonl")):
    m = re.match(r"t1-([AB])-s(\d+)-(\d+)-(\w+)\.jsonl", p.name)
    s = last(p)
    if not m or not s:
        continue
    key = (m.group(2), int(m.group(3)), m.group(4))
    r = rows.setdefault(key, dict(tok=0, dec=0., steps=0, hashes={}, spec={k: 0 for k in SPEC}, fuse={k: 0 for k in FUSE},
                                  hop={k: 0 for k in HOP}, halves=""))
    tok, tps = s.get("output_tokens") or 0, s.get("decode_tok_s") or 0
    r["tok"] += tok; r["dec"] += tok / tps if tps else 0; r["steps"] += s.get("batch_steps") or 0
    r["halves"] += m.group(1)
    r["hashes"].update({k: v[:12] for k, v in (s.get("hashes") or {}).items()})
    for k, v in delta(p.stem, SPEC, "spec_sampling").items():
        r["spec"][k] += v
    for k, v in delta(p.stem, FUSE).items():
        r["fuse"][k] += v
    for k, v in delta(p.stem, HOP).items():
        r["hop"][k] += v
for r in rows.values():
    r["ts"] = r["tok"] / r["dec"] if r["dec"] else 0
    r["ms"] = 1000 * r["dec"] / r["steps"] if r["steps"] else 0
    r["tpst"] = r["tok"] / r["steps"] if r["steps"] else 0
out = {}
for seed in sorted({k[0] for k in rows}):
    ks = sorted(k for k in rows if k[0] == seed)
    cs = [rows[k] for k in ks if k[2] == "C"]
    cms = sum(c["ms"] for c in cs) / len(cs) if cs else 0
    cts = sum(c["ts"] for c in cs) / len(cs) if cs else 0
    print(f"\n### seed {seed} (control average {cms:.3f} ms, {cts:.2f} tok/s; controls {' / '.join(f'{c['ms']:.3f}' for c in cs)})\n")
    print("| # | Arm | tok/s | Tokens/step | Step ms | Δ ms vs control avg | Δ tok/s | fused steps | saved/step prep / hop / entry | declined capture / grid / path | timeouts / violations | spec steps / proposed / accepted | Text |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|---|---|---|---|---|")
    ref = None
    for k in ks:
        r = rows[k]
        h = " ".join(r["hashes"][t] for t in sorted(r["hashes"]))
        ref = ref or h
        f, sp = r["fuse"], r["spec"]
        st = f["decode_fuse_steps"] or 0
        per = " / ".join(f"{f[f'decode_fuse_{g}_launches'] / st:.1f}" if st else "0" for g in ("prep", "hop", "entry"))
        d = r["ms"] - cms
        if k[2] not in ("C", "W"):
            out.setdefault(seed, {})[k[2]] = dict(dms=round(d, 4), pct=round(100 * (r["ts"] / cts - 1), 2),
                                                  vs_each_ms=[round(r["ms"] - c["ms"], 4) for c in cs])
        print(f"| {k[1]} | {k[2]} | {r['ts']:.2f} | {r['tpst']:.3f} | {r['ms']:.3f} | {d:+.3f} | {100 * (r['ts'] / cts - 1):+.2f} % | {st} | {per} | "
              f"{f['decode_fuse_declined_capture']} / {f['decode_fuse_declined_grid']} / {f['decode_fuse_declined_path']} | "
              f"{r['hop']['hop_fusion_timeouts']} / {r['hop']['hop_fusion_order_violations']} | "
              f"{sp['steps']} / {sp['proposed']} / {sp['accepted']} | {'=' if h == ref else 'DIFF'} |")
    print(f"\ntext ({seed}): {ref}")


def side(prefix, title):
    ps = sorted(D.glob(f"{prefix}-*.jsonl"))
    if not ps:
        return
    print(f"\n### {title}\n")
    for p in ps:
        w = lines(p)
        meas = [x for x in w if "wave" in x and not x.get("warmup")]
        f = delta(p.stem, FUSE); hp = delta(p.stem, HOP)
        if meas and "upstream_tok_s" in meas[0]:
            up = [round(x["upstream_tok_s"], 2) for x in meas]
            sig = [(rr.get("content_sha256", "")[:12], rr.get("reasoning_sha256", "")[:12]) for x in w for rr in x.get("rows", [])]
            print(f"{p.stem}: measured waves upstream tok/s {up} mean {sum(up) / len(up):.2f}; fused steps {f['decode_fuse_steps']}; "
                  f"timeouts {hp['hop_fusion_timeouts']}; outputs (content, reasoning) per wave {sig}")
        else:
            lw = [x for x in w if x.get("aggregate_decode_tok_s") and not x.get("warmup")]
            agg = [round(x["aggregate_decode_tok_s"], 1) for x in lw]
            print(f"{p.stem}: C6 measured waves aggregate tok/s mean {sum(agg) / len(agg) if agg else 0:.1f} ({len(agg)} waves); "
                  f"fused steps {f['decode_fuse_steps']}; timeouts {hp['hop_fusion_timeouts']}; summary {json.dumps({k: v for k, v in w[-1].items() if not isinstance(v, (list, dict))})[:300]}")


side("ed", "code-edit fixture (edit_scaling --clients 1 --waves 3 --vary 7)")
side("cf", "confirmation (C6 --rounds 10, 25k six-edit burst)")
print("\n" + json.dumps(out, indent=1))
