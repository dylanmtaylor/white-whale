#!/usr/bin/env python3
"""table.py: the report tables (tails during decode, planning C3/C2, bracket guards, identity) from Ca, X, Cb, XL."""
import json, os, re, statistics as st
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARMS = ["Ca", "X", "Cb"]
jl = lambda p: [json.loads(l) for l in open(p) if l.strip().startswith("{")] if os.path.exists(p) else []

print("## tails during 6-client decode: TTFT s (td1/td2), decoder rate during prefill as share of the wave's reference")
solo = {(r["seed"]): r for n in ("ts1", "ts2") for r in jl(f"{R}/XL/{n}.jsonl")}
rows = {}
for a in ARMS:
    for n in ("td1", "td2"):
        for r in jl(f"{R}/{a}/{n}.jsonl"):
            if r["kind"] == "tail":
                rows.setdefault(r["words"], {}).setdefault(a, []).append(r)
print("| words | tokens | solo TTFT | " + " | ".join(f"{a} TTFT" for a in ARMS) + " | " + " | ".join(f"{a} dec share" for a in ARMS) + " | " + " | ".join(f"{a} = solo" for a in ARMS) + " |")
for w in sorted(rows):
    rs = rows[w]
    tok = rs[ARMS[0]][0]["prompt_tokens"]
    so = [solo[r["seed"]]["ttft_s"] for r in rs[ARMS[0]] if r["seed"] in solo]
    cell = lambda a, k, f: "/".join(f.format(r[k]) for r in rs.get(a, []))
    same = lambda a: "/".join("y" if r["seed"] in solo and (r["reasoning_sha"], r["content_sha"]) == (solo[r["seed"]]["reasoning_sha"], solo[r["seed"]]["content_sha"]) else "n" for r in rs.get(a, []))
    print(f"| {w} | {tok} | " + "/".join(f"{x:.2f}" for x in so) + " | " + " | ".join(cell(a, "ttft_s", "{:.2f}") for a in ARMS) + " | "
          + " | ".join(cell(a, "dec_ratio", "{:.2f}") for a in ARMS) + " | " + " | ".join(same(a) for a in ARMS) + " |")
print()
for a in ARMS:
    waves = [r for n in ("td1", "td2") for r in jl(f"{R}/{a}/{n}.jsonl") if r["kind"] == "wave"]
    tails = [r for n in ("td1", "td2") for r in jl(f"{R}/{a}/{n}.jsonl") if r["kind"] == "tail"]
    tw = [w for w in waves if w["tails"]]
    print(f"{a}: sum TTFT {sum(t['ttft_s'] for t in tails):.2f} s over {len(tails)} tails; ref decode (tail waves) "
          f"{st.mean(w['ref_dec_tok_s'] for w in tw):.1f}; whole-wave tok/s tail waves {st.mean(w['whole_tok_s'] for w in tw):.1f}, "
          f"warm-up waves {st.mean(w['whole_tok_s'] for w in waves if not w['tails']):.1f}; decoder hashes {sorted(set(h for w in waves for h in w['dec_sha']))[:2]}.. n={len(set(h for w in waves for h in w['dec_sha']))}")
print()
print("## planning")
for run in ("c3", "c2"):
    for a in ARMS:
        recs = jl(f"{R}/{a}/{run}.jsonl"); s = [r for r in recs if r.get("summary")][-1]
        rows_ = [(r.get("client", 0), x) for r in recs if "rows" in r for x in r["rows"]]
        big = [x["ttft_s"] for c, x in rows_ if x.get("ttft_s") is not None and x["prompt_tokens"] - x["restored"] > 2000]
        allt = [x["ttft_s"] for c, x in rows_ if x.get("ttft_s") is not None]
        per = " ".join(f"{c['decode_tok_s']:.1f}" for c in s["clients_summary"])
        print(f"| {run} | {a} | {s['sha256'][:12]} | {per} | {s['aggregate_tok_s']} | {s['wall_s']:.0f} | {len(big)}: {st.mean(big):.2f} / {st.median(big):.2f} | {sum(allt):.1f} |")
print()
print("## bracket guards")
for a in ARMS:
    t = open(f"{R}/{a}/wb/runner.log").read()
    pr = re.findall(r"prime (prime\S*): ([\d.]+) s", t)
    ph = re.findall(r"(c6|c1|25k): [\d.]+ s, hashes (\S+), (?:step_ms=([\d.]+), )?(?:forward_ms=([\d.]+), )?(?:tok_s=([\d.]+))?", t)
    print(a, pr, [(p[0], p[1], p[2] or p[3], p[4]) for p in ph], re.findall(r"needle: [\d.]+ s, hashes (\S+)", t))
