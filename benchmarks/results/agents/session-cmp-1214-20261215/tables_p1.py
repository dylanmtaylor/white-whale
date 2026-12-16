"""usage: tables_p1.py BOOT...: Part 1 tables of session cmp-1214 (from session transient-headroom's tables.py). One row per
boot. Speed: planning C1 T = 1 = output tokens / decode seconds over halves A + B (the measured passes 1-M / 2-M), step
ms = decode seconds / batch steps; C1 / C6 404k = the harness arm's median wave tok/s and step ms (arms.jsonl); 25k = the
arm's 25k phase; cg = coding guard C6 after planning. Drafter uploads per batch step (pinned / pageable) and expert
misses per batch step from /metrics deltas (decode_moe draft_uploads_*, expert_cache misses) over the same windows."""
import json, os, sys
S = os.path.dirname(os.path.abspath(__file__))
def rows(path):
    return [json.loads(l) for l in open(path) if l.strip().startswith("{")]
def summ(path):
    r = rows(path)
    return ([x for x in r if x.get("summary")] or r or [{}])[-1]
def g(m, key, sub):
    return ((m.get(sub) or {}) if sub else m).get(key, 0)
def md(a, b, key, sub=None):
    return g(b, key, sub) - g(a, key, sub)
def load(p):
    return json.load(open(p))
def rates(a, b):
    st = max(1, md(a, b, "batch_steps"))
    return (md(a, b, "draft_uploads_pinned", "decode_moe") / st, md(a, b, "draft_uploads_pageable", "decode_moe") / st,
            md(a, b, "misses", "expert_cache") / st, st)
def hold(o, tag):
    return rates(load(f"{o}/metrics-{tag}-before.json"), load(f"{o}/metrics-{tag}-after.json"))
def planning(o, seed, i):
    tok = sec = 0; pin = pag = miss = steps = 0
    for h in "AB":
        tag = f"t1-{h}-s{seed}-{i}-M"
        s = summ(f"{o}/{tag}.jsonl")
        t, r = s.get("output_tokens") or 0, s.get("decode_tok_s") or 0
        tok += t; sec += t / r if r else 0
        p, q, m, st = hold(o, tag); pin += p * st; pag += q * st; miss += m * st; steps += st
    return tok / sec, 1000 * sec / steps, pin / steps, pag / steps, miss / steps
boots = sys.argv[1:]
plan = lambda b: open(f"{S}/run.log").read().split(f"boot {b} image=")[1].split("WW_COLD_PLAN=/plans/")[1].split("]")[0].replace(".json", "")
print("| Boot | Plan | Planning T=1 s1000 tok/s (step ms) | s20261210 tok/s (step ms) | C1 404k tok/s (step ms) | C6 404k tok/s (step ms) | 25k tok/s | Coding guard tok/s | Planning greedy tok/s | gf digest |")
print("|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
D = {}
for b in boots:
    d = f"{S}/{b}"; o = f"{d}/runs"
    arm = json.loads(open(f"{d}/arms.jsonl").readline())["phases"]
    p1 = planning(o, 1000, 1); p2 = planning(o, 20261210, 2)
    cg = summ(f"{o}/cg.jsonl"); cgt = cg.get("median_decode_tok_s") or cg.get("aggregate_decode_tok_s")
    gfs = summ(f"{o}/gf.jsonl")
    a = {k: load(f"{d}/C1/metrics-{k}.json") for k in ("before", "c6", "c1", "25k")}
    D[b] = dict(p1=p1, p2=p2, c1=rates(a["c6"], a["c1"]), c6=rates(a["before"], a["c6"]), cg=hold(o, "cg"), gf=hold(o, "gf"))
    print(f"| {b} | `{plan(b)}` | {p1[0]:.1f} ({p1[1]:.2f}) | {p2[0]:.1f} ({p2[1]:.2f}) | {arm['c1']['median_up_tok_s']} ({arm['c1'].get('step_ms')}) | "
          f"{arm['c6']['median_up_tok_s']} ({arm['c6'].get('step_ms')}) | {arm.get('25k', {}).get('tok_s', '–')} | {cgt:.1f} | {gfs.get('decode_tok_s', 0):.1f} | {gfs.get('sha256', '')[:12]} |")
print("\nDrafter slot uploads per batch step, pinned / pageable (expert misses per batch step, all layers)\n")
print("| Boot | Planning T=1 s1000 | s20261210 | C1 404k | C6 404k | Coding guard | Planning greedy |")
print("|---|---:|---:|---:|---:|---:|---:|")
for b in boots:
    x = D[b]
    f = lambda pin, pag, miss: f"{pin:.3f} / {pag:.3f} ({miss:.2f})"
    print(f"| {b} | {f(*x['p1'][2:])} | {f(*x['p2'][2:])} | {f(*x['c1'][:3])} | {f(*x['c6'][:3])} | {f(*x['cg'][:3])} | {f(*x['gf'][:3])} |")
