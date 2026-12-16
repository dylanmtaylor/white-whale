#!/usr/bin/env python3
"""Session V two-run table (2026-12-14: two runs per engine by the user's decision, N1 N2 / V1 V2).
Reads runs.jsonl (final_tbl.py) and app_runs.jsonl (app_tbl.py) and prints, per fixture: White Whale run 1 / run 2 and
mean, vLLM run 1 / run 2 and mean, and Delta % = (White Whale mean - vLLM mean) / vLLM mean. For time rows a negative
Delta means White Whale is faster; for rate rows a positive Delta means White Whale is faster.
Usage: python3 -I two_run_tbl.py <dir> N1 N2 -- V1 V2      (--appendix N3: one-column table of other runs)"""
import json
import sys
from pathlib import Path
from statistics import mean

d = Path(sys.argv[1]); args = sys.argv[2:]
appendix = None
if "--appendix" in args:
    appendix = args[args.index("--appendix") + 1:]; args = args[:args.index("--appendix")]
NAT = args[:args.index("--")]; VLL = args[args.index("--") + 1:]
SUF = "-all" if "--appendix" in sys.argv else ""
runs = {r["label"]: r for r in map(json.loads, (d / f"runs{SUF}.jsonl").read_text().splitlines())}
apps = {r["label"]: r for r in map(json.loads, (d / f"app_runs{SUF}.jsonl").read_text().splitlines())}


def cold(sz):
    return lambda r: mean([r[f"pa_{sz}_ttft"], r[f"pb_{sz}_ttft"]])


def arm(a, k="decode_tok_s"):
    return lambda L: (apps[L]["arms"].get(a) or {}).get(k)


def turn(c):
    return lambda L: ((apps[L].get("turn") or {}).get(c) or {}).get("median")


def cold25(L):  # six concurrent cold 25.6k edits sharing a prefix: wave 0 of the 25k C6 fixture, slowest first token
    w = [json.loads(x) for x in (d / f"{L}-c6-25k-c6.jsonl").read_text().splitlines() if x.startswith("{")]
    w = [x for x in w if "rows" in x and x.get("wave") == 0]
    return max(y["first_s"] - y["began_s"] for y in w[0]["rows"]) if w else None


def run(k):
    return lambda L: runs[L].get(k)


def runf(f):
    return lambda L: f(runs[L])


ROWS = [  # label, getter(label), unit kind (t = time, r = rate), decimals
    ("Cold TTFT 60k (s, mean of seed sets a and b)", runf(cold("60k")), "t", 2),
    ("Cold TTFT 196k (s)", runf(cold("196k")), "t", 2),
    ("Cold TTFT 505k (s)", runf(cold("505k")), "t", 2),
    ("Warm exact-repeat TTFT 60k (s)", run("pw_60k_ttft"), "t", 3),
    ("Warm exact-repeat TTFT 196k (s)", run("pw_196k_ttft"), "t", 3),
    ("Warm exact-repeat TTFT 505k (s)", run("pw_505k_ttft"), "t", 3),
    ("Six-client 404k cold prime: last first token (s)", run("prime_last_ttft"), "t", 1),
    ("Six-client 404k cold prime: mean TTFT (s)", run("prime_ttft_mean"), "t", 1),
    ("Six-client 404k cold prime: first client's TTFT (s)", run("prime_ttft_min"), "t", 1),
    ("Prime aggregate prefill rate (tok/s)", run("prime_rate"), "r", 0),
    ("Second cold 6 x 404k prefill (C6 wave 0, last first token, s)", run("c6_w0_ttft_max"), "t", 1),
    ("C1 404k coding decode, mean of waves 1-2 (tok/s)", run("c1_mean"), "r", 1),
    ("C1 404k step (ms)", run("c1_step_ms"), "t", 2),
    ("C1 404k tokens per step", run("c1_tokens_per_step"), "r", 2),
    ("C6 404k coding decode, mean of waves 1-2 (tok/s)", run("c6_mean"), "r", 1),
    ("C6 404k step from client spans (ms)", run("c6_step_ms"), "t", 1),
    ("C6 404k tokens per step per sequence", run("c6_tokens_per_step"), "r", 2),
    ("C6 404k first token after the prime, slowest client (s)", run("c6_w1_ttft_max"), "t", 2),
    ("C1 404k first token (s)", run("c1_w1_ttft_max"), "t", 2),
    ("25.6k edits C1, measured wave (tok/s)", run("k25c1_med"), "r", 1),
    ("25.6k edits C6, measured wave (tok/s)", run("k25c6_med"), "r", 1),
    ("Six concurrent cold 25.6k edits sharing a prefix (C6 wave 0), slowest first token (s)", cold25, "t", 2),
    ("25.6k edits C6, measured wave, median first token (s)", run("k25c6_ttft"), "t", 2),
    ("Short coding decode C1, median of 6 waves (tok/s)", run("s1_med"), "r", 1),
    ("Short coding decode C4 (tok/s)", run("s4_med"), "r", 1),
    ("Short coding decode C6 (tok/s)", run("s6_med"), "r", 1),
    ("400k essays pass 1: cold prime of six ~401k (s)", run("e400k_prime_s"), "t", 1),
    ("400k essays pass 1: decode, mean of 2 waves (tok/s)", runf(lambda r: mean(r["e400k_waves"])), "r", 1),
    ("400k essays pass 2: restore six cached ~401k (s)", run("e400k2_prime_s"), "t", 2),
    ("400k essays pass 2: decode, mean of 2 waves (tok/s)", runf(lambda r: mean(r["e400k2_waves"])), "r", 1),
    ("400k needles: hits of 5", run("n400_ok"), "r", 0),
    ("400k needles: mean s per request", runf(lambda r: mean(r["n400_s"])), "t", 1),
    ("Planning C1, T = 0 (tok/s)", arm("plan-t0"), "r", 1),
    ("Planning C1, T = 1, seed base 1000 (tok/s)", arm("plan-t1-s1000"), "r", 1),
    ("Planning C1, T = 1, seed base 20261210 (tok/s)", arm("plan-t1-s20261210"), "r", 1),
    ("Planning C3, T = 1, aggregate (tok/s)", arm("plan-c3-t1-s1000", "aggregate_tok_s"), "r", 1),
    ("Default (code) set C1, T = 0 (tok/s)", arm("code-t0"), "r", 1),
    ("Default set C1, T = 1, seed base 20261210 (tok/s)", arm("code-t1-s20261210"), "r", 1),
    ("Agent turns: tool turns, median TTFT (s)", turn("tool"), "t", 3),
    ("Agent turns: user turns, median TTFT (s)", turn("user"), "t", 3),
    ("Agent turns: all requests, median TTFT (s)", turn("all"), "t", 3),
    ("Boot to serving (s)", run("boot_s"), "t", 0),
]


def f(v, nd):
    if v is None:
        return "-"
    return f"{v:,.{nd}f}"


if appendix:
    print("| Fixture | " + " | ".join(appendix) + " |")
    print("|---|" + "---:|" * len(appendix))
    for name, g, _, nd in ROWS:
        print(f"| {name} | " + " | ".join(f(g(L), nd) for L in appendix) + " |")
    sys.exit(0)
print(f"| Fixture | White Whale {NAT[0]} / {NAT[1]} | WW mean | vLLM {VLL[0]} / {VLL[1]} | vLLM mean | Δ % |")
print("|---|---:|---:|---:|---:|---:|")
for name, g, kind, nd in ROWS:
    a = [g(L) for L in NAT]; b = [g(L) for L in VLL]
    if any(x is None for x in a + b):
        print(f"| {name} | {' / '.join(f(x, nd) for x in a)} | - | {' / '.join(f(x, nd) for x in b)} | - | - |"); continue
    ma, mb = mean(a), mean(b)
    dlt = (ma - mb) / mb * 100 if mb else 0.0
    print(f"| {name} | {f(a[0], nd)} / {f(a[1], nd)} | **{f(ma, nd)}** | {f(b[0], nd)} / {f(b[1], nd)} | **{f(mb, nd)}** | {dlt:+.1f} % |")
