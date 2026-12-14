#!/usr/bin/env python3
"""usage: t_cmp.py: session AD step 4 table. Boot C (white-whale:a6c6072) against boot X (white-whale:4c1fe9e), planning
C1 T = 1, halves A + B per arm (hold_t1.sh). Per boot and seed: tok/s, step ms (decode s / batch steps), the task text
hashes, spec_sampling deltas, misses per step, step_timing draft / forward / finish ms per timed step (WW_STEP_TIMING=1;
finish holds the verification), and hop_fusion_timeouts / hop_fusion_aborts at the end of the hold."""
import json, pathlib, re
S = pathlib.Path(__file__).resolve().parent
SPEC = ("steps", "proposed", "accepted", "residual_resamples", "fallback_resamples", "verify_split_rounds", "verify_prefetch_rounds")


def lines(p):
    return [json.loads(x) for x in open(p) if x.strip().startswith("{")]


def met(d, tag, w):
    try:
        return json.load(open(d / f"metrics-{tag}-{w}.json"))
    except (OSError, ValueError):
        return {}


def load(boot):
    d = S / boot / "runs"
    rows = {}
    for p in sorted(d.glob("t1-[AB]-s*.jsonl")):
        m = re.match(r"t1-([AB])-s(\d+)-(\d+)-(\w+)\.jsonl", p.name)
        s = [x for x in lines(p) if x.get("summary")]
        if not m or not s:
            continue
        s = s[-1]
        r = rows.setdefault((m.group(2), int(m.group(3)), m.group(4)), dict(tok=0, dec=0., steps=0, ms=0, miss=0, h={}, spec={k: 0 for k in SPEC}, st={"steps": 0, "draft_ms_sum": 0., "forward_ms_sum": 0., "finish_ms_sum": 0.}))
        tok, tps = s.get("output_tokens") or 0, s.get("decode_tok_s") or 0
        r["tok"] += tok; r["dec"] += tok / tps if tps else 0; r["steps"] += s.get("batch_steps") or 0
        r["h"].update({k: v[:12] for k, v in (s.get("hashes") or {}).items()})
        a, b = met(d, p.stem, "before"), met(d, p.stem, "after")
        r["ms"] += b.get("batch_steps", 0) - a.get("batch_steps", 0)
        r["miss"] += (b.get("expert_cache") or {}).get("misses", 0) - (a.get("expert_cache") or {}).get("misses", 0)
        for k in SPEC:
            r["spec"][k] += (b.get("spec_sampling") or {}).get(k, 0) - (a.get("spec_sampling") or {}).get(k, 0)
        for k in r["st"]:
            r["st"][k] += (b.get("step_timing") or {}).get(k, 0) - (a.get("step_timing") or {}).get(k, 0)
    end = {}
    for f in ("metrics-t1-end.json",):
        try:
            m = json.load(open(d / f)); end = {k: m.get(k) for k in ("hop_fusion_timeouts", "hop_fusion_aborts", "hop_fusion_order_violations")}
        except OSError:
            pass
    return rows, end


out = {}
for boot in ("C", "X"):
    rows, end = load(boot)
    out[boot] = (rows, end)
    print(f"\nboot {boot}: end counters {end}")
    for k in sorted(rows):
        r = rows[k]
        st = r["st"]; n = st["steps"] or 1
        print(f"  seed {k[0]} #{k[1]} {k[2]:2s} tok/s {r['tok'] / r['dec']:.2f} step {1000 * r['dec'] / r['steps']:.3f} ms "
              f"tok/step {r['tok'] / r['steps']:.3f} misses/step {r['miss'] / max(r['ms'], 1):.3f} spec {tuple(r['spec'].values())} "
              f"timed {st['steps']} draft/fwd/finish {st['draft_ms_sum'] / n:.3f}/{st['forward_ms_sum'] / n:.3f}/{st['finish_ms_sum'] / n:.3f} "
              f"text {' '.join(r['h'][t] for t in sorted(r['h']))}")
print("\n| Seed | C step ms | X step ms | Δ ms | C tok/s | X tok/s | Δ tok/s | finish ms/timed step C / X | texts equal | spec equal |")
print("|---|---:|---:|---:|---:|---:|---:|---|---|---|")
rc, rx = out["C"][0], out["X"][0]
for seed in ("1000", "20261210"):
    c = [r for k, r in rc.items() if k[0] == seed and k[2] != "W"]
    x = [r for k, r in rx.items() if k[0] == seed and k[2] != "W"]
    if not c or not x:
        continue
    c, x = c[0], x[0]
    cm, xm = 1000 * c["dec"] / c["steps"], 1000 * x["dec"] / x["steps"]
    ct, xt = c["tok"] / c["dec"], x["tok"] / x["dec"]
    fc = c["st"]["finish_ms_sum"] / max(c["st"]["steps"], 1); fx = x["st"]["finish_ms_sum"] / max(x["st"]["steps"], 1)
    print(f"| {seed} | {cm:.3f} | {xm:.3f} | {xm - cm:+.3f} | {ct:.2f} | {xt:.2f} | {100 * (xt / ct - 1):+.2f} % | {fc:.3f} / {fx:.3f} | {c['h'] == x['h']} | {c['spec'] == x['spec']} |")
