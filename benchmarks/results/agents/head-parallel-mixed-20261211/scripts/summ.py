#!/usr/bin/env python3
"""summ.py ARM...: per arm the planning C3/C2/C1/solo hashes and speed, tail_decode TTFT + decoder rates, agent_tail."""
import json, statistics as st, sys, os
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def jl(p):
    try:
        return [json.loads(l) for l in open(p) if l.strip().startswith("{")]
    except FileNotFoundError:
        return []

def plan(arm, run):
    recs = jl(f"{R}/{arm}/{run}.jsonl")
    s = [r for r in recs if r.get("summary")]
    if not s:
        return None
    s = s[-1]
    tasks = [r for r in recs if "rows" in r]
    out = dict(sha=s["sha256"][:12], hashes={k: v[:6] for k, v in s["hashes"].items()}, agg=s.get("aggregate_tok_s"),
               decode=s.get("decode_tok_s"), wall=s.get("wall_s"), errors=len(s.get("errors") or []))
    if s.get("clients_summary"):
        out["per_client"] = [(c["client"], c["decode_tok_s"]) for c in s["clients_summary"]]
    rows = [(r.get("client", 0), x) for r in tasks for x in r["rows"]]
    big = [x["ttft_s"] for c, x in rows if x.get("ttft_s") is not None and x["prompt_tokens"] - x["restored"] > 2000]
    allt = [x["ttft_s"] for c, x in rows if x.get("ttft_s") is not None]
    out["ttft_gt2k"] = (len(big), round(st.mean(big), 3) if big else None, round(st.median(big), 3) if big else None)
    out["ttft_all"] = (len(allt), round(st.mean(allt), 3) if allt else None, round(sum(allt), 2))
    return out

for arm in sys.argv[1:]:
    print(f"== {arm}")
    for run in ("c3", "c2", "c1", "s1", "s2"):
        p = plan(arm, run)
        if p:
            print(f"  {run}: {json.dumps(p)}")
    for run in ("td1", "td2", "ts1", "ts2"):
        recs = jl(f"{R}/{arm}/{run}.jsonl")
        if not recs:
            continue
        for r in recs:
            if r["kind"] == "tail":
                print(f"  {run} tail w{r['wave']} {r['words']:5d}w {r['prompt_tokens']:6d}tok ttft {r['ttft_s']:.3f}"
                      + (f" dec {r['dec_tok_s_during']:.1f} ratio {r['dec_ratio']} ovl {r['overlapped']}" if 'dec_ratio' in r else "")
                      + f" sha {r['reasoning_sha'][:8]}/{r['content_sha'][:8]}")
            else:
                print(f"  {run} wave {r['wave']} ref {r['ref_dec_tok_s']} whole {r['whole_tok_s']} fin {set(r['dec_finish'])} toks {r['dec_tokens']} dsha {r['dec_sha']}")
    for r in jl(f"{R}/{arm}/at/at-tails.jsonl"):
        print(f"  at tail {r['prompt_tokens']:6d}tok ttft {r['ttft_s']:.3f} sha {r['reasoning_sha256'][:8]}/{r.get('content_sha256','')[:8]}")
    s = f"{R}/{arm}/at/summary.log"
    if os.path.exists(s):
        print("  at:", open(s).read().strip())
    b = f"{R}/{arm}/wb/bracket.txt"
    if os.path.exists(b):
        print(open(b).read())
