#!/usr/bin/env python3
"""usage: tables.py [BOOT...]: session pack-1214 tables (CPU, from the saved runs).
1. Harness arm C per boot (warm_bracket arms.jsonl): C6 404k step / forward ms, tokens per step, C1 404k step ms and
   tokens per step (tok/s = tokens / step), 25k tok/s, plan1 tok/s, hashes.
2. Planning C1 T = 1 per boot and seed (hold_i.sh measured arm M, halves A + B summed): tok/s, step ms (decode s /
   batch steps), tokens per step, expert misses per step, spec proposed / accepted per spec step, task hashes.
3. Coding guard cg (C6 404k --rounds 4 after planning): median tok/s, misses per step.
4. Tuning arms (I2/tune): the same per arm, plus C1 / C6 404k medians."""
import json, pathlib, re, statistics, sys
S = pathlib.Path(__file__).resolve().parent


def lines(p):
    try:
        return [json.loads(x) for x in open(p) if x.strip().startswith("{")]
    except OSError:
        return []


def met(d, tag, w):
    try:
        return json.load(open(d / f"metrics-{tag}-{w}.json"))
    except (OSError, ValueError):
        return {}


def delta(d, tag):
    a, b = met(d, tag, "before"), met(d, tag, "after")
    g = lambda m, k, sub=None: ((m.get(sub) or {}) if sub else m).get(k, 0) or 0
    return dict(steps=g(b, "batch_steps") - g(a, "batch_steps"),
                miss=g(b, "misses", "expert_cache") - g(a, "misses", "expert_cache"),
                **{f"spec_{k}": g(b, k, "spec_sampling") - g(a, k, "spec_sampling") for k in ("steps", "proposed", "accepted")})


def t1(d, tags):
    r = dict(tok=0, dec=0., steps=0, miss=0, h={}, spec_steps=0, spec_proposed=0, spec_accepted=0)
    for tag in tags:
        s = [x for x in lines(d / f"{tag}.jsonl") if x.get("summary")]
        if not s:
            return None
        s = s[-1]
        tok, tps = s.get("output_tokens") or 0, s.get("decode_tok_s") or 0
        r["tok"] += tok; r["dec"] += tok / tps if tps else 0; r["steps"] += s.get("batch_steps") or 0
        r["h"].update({k: v[:8] for k, v in (s.get("hashes") or {}).items()})
        dl = delta(d, tag)
        r["miss"] += dl["miss"]
        for k in ("spec_steps", "spec_proposed", "spec_accepted"):
            r[k] += dl[k]
    return r


def fmt_t1(r):
    if not r:
        return "missing"
    return (f"tok/s {r['tok'] / r['dec']:7.2f}  step {1000 * r['dec'] / r['steps']:6.3f} ms  tok/step {r['tok'] / r['steps']:.3f}  "
            f"misses/step {r['miss'] / max(r['steps'], 1):.3f}  prop/acc per spec step {r['spec_proposed'] / max(r['spec_steps'], 1):.2f}/"
            f"{r['spec_accepted'] / max(r['spec_steps'], 1):.2f}  hashes {'/'.join(v for _, v in sorted(r['h'].items()))}")


def ld(d, tag):
    recs = lines(d / f"{tag}.jsonl")
    waves = [x for x in recs if "aggregate_decode_tok_s" in x]
    meas = [x for x in waves if not x.get("warmup")]
    dl = delta(d, tag)
    if not meas:
        return "missing"
    spw = dl["steps"] / len(waves) if waves and dl["steps"] else None
    out = f"median tok/s {statistics.median(x['aggregate_decode_tok_s'] for x in meas):7.1f}"
    if spw:
        out += f"  step {statistics.mean(x['decode_span_s'] for x in meas) / spw * 1000:6.2f} ms  misses/step {dl['miss'] / dl['steps']:.2f}"
    hs = [[y["sha256"][:8] for y in x.get("rows", [])] for x in waves]
    out += f"  hashes {'same' if hs and all(h == hs[0] for h in hs) else 'DIFFER'} {hs[0] if hs else ''}"
    return out


boots = sys.argv[1:] or [p.name for p in sorted(S.iterdir()) if (p / "arms.jsonl").exists()]
print("== 1. harness arm C (warm_bracket)")
for b in boots:
    for a in lines(S / b / "arms.jsonl"):
        ph = a["phases"]
        c6, c1, k25, p1 = ph.get("c6", {}), ph.get("c1", {}), ph.get("25k", {}), ph.get("plan1", {})
        c1t = (c1.get("tokens_per_step") or 0) / (c1.get("step_ms") or 1) * 1000
        print(f"{b:4} {a['name']:3} C6 step {c6.get('step_ms')} fwd {c6.get('forward_ms')} tok/st {c6.get('tokens_per_step')} "
              f"(~{6 * 768 / max((c6.get('steps_per_wave') or 1), 1) / (c6.get('step_ms') or 1) * 1000:.0f} tok/s) | C1 step {c1.get('step_ms')} "
              f"tok/st {c1.get('tokens_per_step')} (~{c1t:.1f} tok/s) | 25k {k25.get('tok_s')} | plan1 {p1.get('tok_s')} | "
              f"hashes {[(k, v['hashes']['good'], v['hashes']['total']) for k, v in ph.items()]}")
print("\n== 2. planning C1 T = 1 (measured arm, halves A + B)")
for b in boots:
    d = S / b / "runs"
    for p in sorted(d.glob("t1-A-s*-*-M.jsonl")):
        m = re.match(r"t1-A-s(\d+)-(\d+)-M", p.stem)
        tags = [p.stem, p.stem.replace("t1-A-", "t1-B-")]
        print(f"{b:4} seed {m.group(1):>8}  {fmt_t1(t1(d, tags))}")
print("\n== 3. coding guard (C6 404k after planning)")
for b in boots:
    print(f"{b:4} {ld(S / b / 'runs', 'cg')}")
for b in boots:
    tune = S / b / "tune"
    if not tune.exists():
        continue
    print(f"\n== 4. tuning arms ({b}, runtime flips)")
    arms = sorted({re.match(r"(\d+-[A-Za-z0-9]+)-", p.name).group(1) for p in tune.glob("*-c6.jsonl")}, key=lambda x: int(x.split("-")[0]))
    for a in arms:
        for s in ("1000", "20261210"):
            print(f"{b:3} {a:6} T=1 seed {s:>8}  {fmt_t1(t1(tune, [f'{a}-t1-A-s{s}', f'{a}-t1-B-s{s}']))}")
        print(f"{b:3} {a:6} C1 404k  {ld(tune, f'{a}-c1')}")
        print(f"{b:3} {a:6} C6 404k  {ld(tune, f'{a}-c6')}")
