"""Per-request thinking regime of the planning passes: code share of each request's reasoning (line heuristic over the
transcript), thinking tok/s, drafted accepted / proposed per drafted step and gated share from the request's
thinking_probe. Usage: requests.py APP_DIR PASS TRANSCRIPT_DIR"""
import json, re, sys, glob, os
d, name, trd = sys.argv[1:4]
CODE = re.compile(r"\s*(def |class |import |from |fn |let |const |interface |type |export |\}|\{|<|//|#\[|pub |use |"
                  r"async |await |return |@|if |for |\)|\]|cur\.|conn\.)")
recs = [json.loads(l) for l in open(os.path.join(d, name + ".jsonl"))]
tasks = [r for r in recs if "rows" in r]
def code_share(text):
    if not text:
        return 0.0
    fence = sum(len(x) for x in re.findall(r"```.*?```", text, re.S))
    lines = sum(len(l) + 1 for l in text.splitlines() if CODE.match(l))
    return min(1.0, max(fence, lines) / len(text))
buckets = {"prose (<15% code)": [], "mixed (15-50%)": [], "code (>=50%)": []}
print(f"| task | req | thinking tok | code share | thinking tok/s | drafted acc/prop per step | gated steps | finish |")
print("|---|---:|---:|---:|---:|---|---:|---|")
for t in tasks:
    tr = json.load(open(os.path.join(trd, t["project"] + ".json")))["messages"]
    asst = [m for m in tr if m["role"] == "assistant"][-len(t["rows"]):]
    for i, (row, m) in enumerate(zip(t["rows"], asst)):
        tp = row.get("thinking_probe") or {}
        n = row.get("thinking_tokens") or 0
        cs = code_share(m.get("reasoning_content") or "")
        dr = tp.get("steps_drafted", 0)
        solo = dr + tp.get("steps_gated", 0) + tp.get("steps_other", 0)
        acc = tp.get("drafted_accepted", 0) / dr if dr else None
        prop = tp.get("drafted_proposed", 0) / dr if dr else None
        if n >= 200 and dr:
            b = "prose (<15% code)" if cs < 0.15 else "mixed (15-50%)" if cs < 0.5 else "code (>=50%)"
            buckets[b].append((n, row.get("thinking_s") or 0, tp))
        print(f"| {t['task']} | {i} | {n} | {cs:.2f} | {row.get('thinking_tok_s') or '-'} | "
              f"{'-' if acc is None else f'{acc:.2f} / {prop:.2f}'} | "
              f"{tp.get('steps_gated', 0)} / {solo} | {row.get('finish')} |")
print()
print("| bucket (requests >= 200 thinking tokens) | requests | thinking tokens | thinking tok/s | drafted acc/prop per step | gated share (steps / time) |")
print("|---|---:|---:|---:|---|---|")
for b, xs in buckets.items():
    if not xs:
        continue
    n = sum(x[0] for x in xs); s = sum(x[1] for x in xs)
    agg = {k: sum(x[2].get(k, 0) for x in xs) for k in ("steps_drafted", "drafted_accepted", "drafted_proposed",
                                                        "steps_gated", "steps_other", "gated_time_ms",
                                                        "drafted_time_ms", "other_time_ms", "probe_ms")}
    solo = agg["steps_drafted"] + agg["steps_gated"] + agg["steps_other"]
    tm = agg["gated_time_ms"] + agg["drafted_time_ms"] + agg["other_time_ms"] - agg["probe_ms"]
    print(f"| {b} | {len(xs)} | {n} | {n / s:.0f} | {agg['drafted_accepted'] / agg['steps_drafted']:.2f} / "
          f"{agg['drafted_proposed'] / agg['steps_drafted']:.2f} | {100 * agg['steps_gated'] / solo:.2f} / "
          f"{100 * (agg['gated_time_ms'] - agg['probe_ms']) / tm:.2f} % |")
