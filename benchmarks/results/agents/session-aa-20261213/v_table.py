#!/usr/bin/env python3
"""usage: v_table.py <runs dir>: session AA normaliser bracket (plan verify-normaliser.md step 3). Per arm (halves
A + B combined): decode tok/s (output tokens / summed decode s), tokens per step, step ms (decode s / batch steps),
text hashes (G2), /metrics spec_sampling deltas (steps, proposed, accepted, residual_resamples; verify_split /
hoisted / prefetch rounds, hoist declined: G3), expert misses per step and capacity_free_mib at the half's end (room
probe, planning-cold-plan.md step 2.1). Each lever arm against the average of the seed's two controls (W excluded)."""
import json, pathlib, re, sys
D = pathlib.Path(sys.argv[1])
SPEC = ("steps", "proposed", "accepted", "residual_resamples", "verify_split_rounds", "verify_hoisted_rounds",
        "verify_prefetch_rounds", "verify_hoist_declined")


def last(p):
    s = [json.loads(x) for x in open(p) if x.strip().startswith("{")]
    s = [x for x in s if x.get("summary")]
    return s[-1] if s else None


def met(tag, when):
    try:
        return json.load(open(D / f"metrics-{tag}-{when}.json"))
    except (OSError, ValueError):
        return {}


rows, room = {}, []
for p in sorted(D.glob("t1-*.jsonl")):
    m = re.match(r"t1-([AB])-s(\d+)-(\d+)-(\w+)\.jsonl", p.name)
    s = last(p)
    if not m or not s:
        continue
    key = (m.group(2), int(m.group(3)), m.group(4))
    r = rows.setdefault(key, dict(tok=0, dec=0., steps=0, hashes={}, spec={k: 0 for k in SPEC}, misses=0, halves=""))
    tok, tps = s.get("output_tokens") or 0, s.get("decode_tok_s") or 0
    r["tok"] += tok; r["dec"] += tok / tps if tps else 0; r["steps"] += s.get("batch_steps") or 0
    r["halves"] += m.group(1)
    r["hashes"].update({k: v[:12] for k, v in (s.get("hashes") or {}).items()})
    a, b = met(p.stem, "before"), met(p.stem, "after")
    sa, sb = a.get("spec_sampling") or {}, b.get("spec_sampling") or {}
    for k in SPEC:
        r["spec"][k] += (sb.get(k) or 0) - (sa.get(k) or 0)
    ea, eb = a.get("expert_cache") or {}, b.get("expert_cache") or {}
    r["misses"] += (eb.get("misses") or 0) - (ea.get("misses") or 0)
    if key[2] in ("C", "W"):
        room.append(dict(tag=p.stem, capacity_free_mib=eb.get("capacity_free_mib"), above_budget=eb.get("above_budget"),
                         room_per_gpu_mib=(eb.get("capacity_free_mib") or 0) / 2 - 1024 - 2048,
                         mem_used=[g.get("mem_used") for g in b.get("gpu") or []] if isinstance(b.get("gpu"), list) else None))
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
    print(f"\n### seed {seed} (control average {cms:.3f} ms, {cts:.2f} tok/s)\n")
    print("| # | Arm | tok/s | Tokens/step | Step ms | Δ ms vs control avg | Δ tok/s | split / hoisted / prefetch rounds | declined | spec steps / proposed / accepted / resamples | misses/step | Text |")
    print("|---:|---|---:|---:|---:|---:|---:|---|---:|---|---:|---|")
    ref = None
    for k in ks:
        r = rows[k]
        h = " ".join(r["hashes"][t] for t in sorted(r["hashes"]))
        ref = ref or h
        sp = r["spec"]
        cnt = (sp["steps"], sp["proposed"], sp["accepted"], sp["residual_resamples"])
        d = r["ms"] - cms
        if k[2] not in ("C", "W"):
            out.setdefault(seed, {})[k[2]] = dict(dms=round(d, 4), pct=round(100 * (r["ts"] / cts - 1), 2),
                                                  vs_each_ms=[round(r["ms"] - c["ms"], 4) for c in cs])
        print(f"| {k[1]} | {k[2]} | {r['ts']:.2f} | {r['tpst']:.3f} | {r['ms']:.3f} | {d:+.3f} | {100 * (r['ts'] / cts - 1):+.2f} % | "
              f"{sp['verify_split_rounds']} / {sp['verify_hoisted_rounds']} / {sp['verify_prefetch_rounds']} | {sp['verify_hoist_declined']} | "
              f"{' / '.join(map(str, cnt))} | {r['misses'] / r['steps'] if r['steps'] else 0:.2f} | {'=' if h == ref else 'DIFF'} |")
    print(f"\ntext ({seed}): {ref}")
print("\nroom probe (control halves):")
for x in room:
    print(json.dumps(x))
print("\n" + json.dumps(out, indent=1))
