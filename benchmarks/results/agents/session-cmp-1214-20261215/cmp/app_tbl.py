#!/usr/bin/env python3
"""Session V planning set and agent-turn TTFT tables (app_build.py arms of final.sh).
Usage: python3 -I app_tbl.py <dir> N1 N2 N3 -- V1 V2 V3   -> app_runs.jsonl + markdown on stdout.
Per run and arm: decode tok/s (output tokens / summed per-task decode s, as vllm_reference's summarize.py), C3 aggregate
and per-client tok/s, thinking tokens per task, accepted / proposed drafts per step (White Whale: app_build's learned +
lookup rounds from the engine log, per batch step; vLLM: vllm:spec_decode_* counter deltas, 1 + accepted / drafts
tokens per step, per-position acceptance), task hashes. Agent-turn fixture (ud1 + ud2, and lu1 + lu2 through LiteLLM):
per request class (turn_ttft.py classify: first / tool / user / repeat) TTFT median and mean per run, pooled over the
two halves."""
import json
import re
import sys
from pathlib import Path
from statistics import mean, median

d = Path(sys.argv[1]).resolve(); args = sys.argv[2:]
NAT = args[:args.index("--")]; VLL = args[args.index("--") + 1:]
sys.path.insert(0, str(d.parents[3] / "harness"))  # session cmp-1214: one directory deeper (cmp/)
sys.path.insert(0, str(d.parents[4] / "tools"))
import turn_ttft  # noqa: E402

ARMS = ["plan-t0", "plan-t1-s1000", "plan-t1-s20261210", "code-t0", "code-t1-s20261210", "plan-c3-t1-s1000"]
LINE = re.compile(r'^(vllm:[a-z_]+)(\{([^}]*)\})?\s+([0-9.eE+-]+)$')


def recs(p):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip().startswith("{")] if p.exists() else []


def prom(L, tag):
    p = d / f"{L}.prom-{tag}.txt"
    if not p.exists():
        return None
    out = {}
    for line in p.read_text().splitlines():
        m = LINE.match(line)
        if not m:
            continue
        metric, _, labels, val = m.groups()
        pos = re.search(r'position="(\d+)"', labels or "")
        key = metric + (f"[{pos.group(1)}]" if pos else "")
        out[key] = out.get(key, 0.0) + float(val)
    return out


def vspec(L, arm):
    a, b = prom(L, f"app-{arm}-before"), prom(L, f"app-{arm}-after")
    if not a or not b:
        return {}
    dd = {k: b[k] - a.get(k, 0.0) for k in b}
    drafts = dd.get("vllm:spec_decode_num_drafts_total", 0)
    prop = dd.get("vllm:spec_decode_num_draft_tokens_total", 0)
    acc = dd.get("vllm:spec_decode_num_accepted_tokens_total", 0)
    pos = [dd.get(f"vllm:spec_decode_num_accepted_tokens_per_pos_total[{i}]", 0) for i in range(5)]
    if not drafts:
        return {}
    return dict(accepted_per_step=acc / drafts, proposed_per_step=prop / drafts, tokens_per_step=1 + acc / drafts,
                per_pos=[round(p / drafts, 3) for p in pos], preemptions=dd.get("vllm:num_preemptions_total", 0))


def arm_metrics(L, arm, engine):
    rr = recs(d / f"{L}-app-{arm}.jsonl")
    tasks = [r for r in rr if "task" in r and "output_tokens" in r]
    summ = next((r for r in rr if r.get("summary")), {})
    if not tasks:
        return None
    out = sum(t["output_tokens"] for t in tasks)
    dec = sum(t["decode_s"] for t in tasks)
    think = sum(t.get("reasoning_tokens") or 0 for t in tasks)
    per_client = {}
    for t in tasks:
        c = per_client.setdefault(t["client"], [0, 0.0]); c[0] += t["output_tokens"]; c[1] += t["decode_s"]
    r = dict(decode_tok_s=out / dec if dec else None, aggregate_tok_s=summ.get("aggregate_tok_s"),
             per_client=[v[0] / v[1] for _, v in sorted(per_client.items()) if v[1]],
             think_per_task=think / len(tasks), tasks=len(tasks), output_tokens=out,
             length_stops=sum(t.get("length_stops", 0) for t in tasks),
             errors=len(summ.get("errors") or []), hashes={t["task"] + f"@{t['client']}": t["sha256"][:12] for t in tasks},
             session_sha=(summ.get("sha256") or "")[:12])
    if engine == "native":
        r.update(accepted_per_step=summ.get("accepted_per_step"), proposed_per_step=summ.get("proposed_per_step"),
                 tokens_per_step=summ.get("tokens_per_step"), spec=summ.get("spec"))
        if r["accepted_per_step"] is None and summ.get("spec"):
            # C3: no per-step figure in the summary; accepted / proposed per learned round instead
            s = summ["spec"].get("learned") or {}
            if s.get("rounds"):
                r.update(accepted_per_round=s["accepted"] / s["rounds"], proposed_per_round=s["proposed"] / s["rounds"])
    else:
        r.update(vspec(L, arm))
    return r


def turn_metrics(L, prefix):
    rows = []
    for h in (1, 2):
        p = d / f"{L}-app-{prefix}{h}.jsonl"
        if p.exists() and recs(p):
            rows += turn_ttft.chain_rows(p)
    if not rows:
        return None
    out = {}
    for c in ("first", "tool", "user", "repeat", "all"):
        t = [x["ttft_s"] for x in rows if (c == "all" or x["cls"] == c) and x["ttft_s"] is not None]
        if t:
            out[c] = dict(n=len(t), median=median(t), mean=mean(t))
    return out


runs = {}
for L in NAT + VLL:
    eng = "native" if L in NAT else "vllm"
    runs[L] = dict(label=L, engine=eng, arms={a: arm_metrics(L, a, eng) for a in ARMS},
                   turn=turn_metrics(L, "ud"), turn_litellm=turn_metrics(L, "lu"))
with open(d / "app_runs.jsonl", "w") as f:
    for r in runs.values():
        f.write(json.dumps(r) + "\n")


def cell(vals, nd=1):
    v = [x for x in vals if isinstance(x, (int, float))]
    if not v:
        return "-", None
    return f"{median(v):,.{nd}f} [{min(v):,.{nd}f}–{max(v):,.{nd}f}]", median(v)


def row(title, fn, hib=True, nd=1):
    a, am = cell([fn(runs[L]) for L in NAT], nd)
    b, bm = cell([fn(runs[L]) for L in VLL], nd)
    ratio = win = "-"
    if am and bm:
        if hib:
            ratio = f"{am / bm:.2f}x"; win = "White Whale" if am > bm else "vLLM"
        else:
            ratio = f"{bm / am:.2f}x"; win = "White Whale" if am < bm else "vLLM"
    print(f"| {title} | {a} | {b} | {ratio} | {win} |")


def g(arm, key):
    return lambda r: (r["arms"].get(arm) or {}).get(key)


print("| Metric | White Whale | vLLM | Ratio | Winner |\n|---|---:|---:|---:|---|")
TITLES = {"plan-t0": "Planning, T = 0", "plan-t1-s1000": "Planning, T = 1, seed base 1000",
          "plan-t1-s20261210": "Planning, T = 1, seed base 20261210", "code-t0": "Default (code) set, T = 0",
          "code-t1-s20261210": "Default set, T = 1, seed base 20261210"}
for a, t in TITLES.items():
    row(f"{t} (tok/s)", g(a, "decode_tok_s"))
row("Planning C3, T = 1, aggregate (tok/s)", g("plan-c3-t1-s1000", "aggregate_tok_s"))
row("Planning C3, T = 1, per client (tok/s, mean of 3)", lambda r: mean((r["arms"].get("plan-c3-t1-s1000") or {}).get("per_client") or [0]) or None)
for a, t in TITLES.items():
    row(f"{t}: accepted drafts per step", g(a, "accepted_per_step"), nd=2)
row("Planning C3: accepted drafts per step (WW: per learned round)",
    lambda r: g("plan-c3-t1-s1000", "accepted_per_step")(r) or g("plan-c3-t1-s1000", "accepted_per_round")(r), nd=2)
for a, t in TITLES.items():
    row(f"{t}: proposed per step", g(a, "proposed_per_step"), nd=2)
for a, t in TITLES.items():
    row(f"{t}: thinking tokens per task", g(a, "think_per_task"), hib=False, nd=0)
for pre, name in (("turn", "direct"), ("turn_litellm", "LiteLLM")):
    for c in ("tool", "user", "all"):
        for s in ("median", "mean"):
            row(f"Agent-turn TTFT ({name}), {c} turns, {s} (s)",
                lambda r, c=c, s=s, pre=pre: ((r.get(pre) or {}).get(c) or {}).get(s), hib=False, nd=3)

print("\nPer-run values:\n")
print("| key | " + " | ".join(runs) + " |\n|---|" + "---|" * len(runs))


def sh(v):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.2f}"
    if isinstance(v, list):
        return "/".join(sh(x) for x in v)
    return str(v)


for a in ARMS:
    for k in ("decode_tok_s", "aggregate_tok_s", "per_client", "accepted_per_step", "proposed_per_step",
              "accepted_per_round", "proposed_per_round", "tokens_per_step", "think_per_task", "length_stops",
              "errors", "session_sha", "per_pos"):
        vals = [(r["arms"].get(a) or {}).get(k) for r in runs.values()]
        if any(v not in (None, [], "") for v in vals):
            print(f"| {a} {k} | " + " | ".join(sh(v) for v in vals) + " |")
for pre in ("turn", "turn_litellm"):
    for c in ("first", "tool", "user", "repeat", "all"):
        vals = [((r.get(pre) or {}).get(c)) for r in runs.values()]
        if any(vals):
            print(f"| {pre} {c} n / median / mean | " + " | ".join(
                f"{v['n']} / {v['median']:.3f} / {v['mean']:.3f}" if v else "-" for v in vals) + " |")
print("\nPlanning T = 0 / code T = 0 hash stability:")
for a in ("plan-t0", "code-t0"):
    for name, labels in (("White Whale", NAT), ("vLLM", VLL)):
        hs = [json.dumps((runs[L]["arms"].get(a) or {}).get("hashes"), sort_keys=True) for L in labels]
        print(f"  {a} {name}: {'identical' if len(set(hs)) == 1 else f'{len(set(hs))} classes'}"
              f" ({', '.join((runs[L]['arms'].get(a) or {}).get('session_sha') or '-' for L in labels)})")
