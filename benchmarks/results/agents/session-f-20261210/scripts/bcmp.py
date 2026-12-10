#!/usr/bin/env python3
"""bcmp.py REF_DIR... -- ARM_JSONL...: per-request TTFT / restored / idle prefill / hash, references (session D G1/G2 app.jsonl) vs arms."""
import json, sys, statistics as st
args = sys.argv[1:]; i = args.index("--"); refs, arms = args[:i], args[i + 1:]
def rows(p):
    out = {}
    for l in open(p):
        if not l.strip(): continue
        r = json.loads(l)
        if r.get("task") and "rows" in r:
            for x in r["rows"]:
                out[(r["task"], r.get("client", 0), x["turn"], x["request"])] = x
    return out
def summ(p):
    return [json.loads(l) for l in open(p) if l.strip() and json.loads(l).get("summary")][-1]
R = [rows(p) for p in refs]; A = [rows(p) for p in arms]
names = [p.split("/")[-2] + "/" + p.split("/")[-1] for p in refs + arms]
keys = sorted(R[0])
print("| request | prompt | " + " | ".join(f"{n} TTFT / restored / idle" for n in names) + " | hash = ref |")
print("|" + "---|" * (3 + len(names)))
diff = 0
for k in keys:
    cells = []
    for D in R + A:
        x = D.get(k)
        cells.append(f"{x['ttft_s']:.2f} / {x.get('restored')} / {x.get('idle_prefill_tokens', 0)}" if x else "–")
    h = R[0][k]["sha256"]; same = all(D.get(k, {}).get("sha256") == h for D in R + A)
    diff += not same
    print(f"| {k[0]}/{k[2]}.{k[3]} | {R[0][k]['prompt_tokens']} | " + " | ".join(cells) + f" | {'=' if same else 'DIFF'} |")
print()
print("| run | requests | Σ TTFT s | mean TTFT s | p95 TTFT s | Σ restored | Σ idle prefill | session sha |")
print("|---|---:|---:|---:|---:|---:|---:|---|")
for n, D, p in zip(names, R + A, refs + arms):
    t = sorted(x["ttft_s"] for x in D.values())
    p95 = t[min(len(t) - 1, int(round(0.95 * (len(t) - 1))))]
    print(f"| {n} | {len(D)} | {sum(t):.2f} | {st.mean(t):.3f} | {p95:.2f} | {sum(x.get('restored') or 0 for x in D.values())} | "
          f"{sum(x.get('idle_prefill_tokens', 0) or 0 for x in D.values())} | {summ(p)['sha256'][:12]} |")
print(f"\nhash differences vs {names[0]}: {diff} of {len(keys)}")
