#!/usr/bin/env python3
"""Arm table + spec-decode counter deltas for the vLLM reference run (vllm_reference.sh output dir)."""
import json
import re
import statistics
import sys
from pathlib import Path

D = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent)
LINE = re.compile(r'^(vllm:[a-z_]+)\{([^}]*)\}\s+([0-9.eE+-]+)$')


def prom(name):
    out = {}
    p = D / f"prom-{name}.txt"
    if not p.exists():
        return None
    for line in p.read_text().splitlines():
        m = LINE.match(line)
        if not m:
            continue
        metric, labels, val = m.groups()
        pos = re.search(r'position="(\d+)"', labels)
        key = metric + (f"[{pos.group(1)}]" if pos else "")
        if "spec_decode" in metric or metric in ("vllm:generation_tokens_total", "vllm:prompt_tokens_total"):
            out[key] = out.get(key, 0.0) + float(val)
    return out


def spec(name):
    a, b = prom(f"{name}-before"), prom(f"{name}-after")
    if not a or not b:
        return None
    d = {k: b[k] - a.get(k, 0.0) for k in b}
    drafts = d.get("vllm:spec_decode_num_drafts_total", 0)
    prop = d.get("vllm:spec_decode_num_draft_tokens_total", 0)
    acc = d.get("vllm:spec_decode_num_accepted_tokens_total", 0)
    pos = [d.get(f"vllm:spec_decode_num_accepted_tokens_per_pos_total[{i}]", 0) for i in range(8)]
    pos = [p for p in pos[:int(round(prop / drafts)) if drafts else 0]]
    return dict(drafts=int(drafts), proposed=int(prop), accepted=int(acc),
                acc_per_step=round(acc / drafts, 3) if drafts else None,
                tokens_per_step=round(1 + acc / drafts, 3) if drafts else None,
                acc_rate=round(acc / prop, 3) if prop else None,
                per_pos=[round(p / drafts, 3) for p in pos] if drafts else None,
                gen_tokens=int(d.get("vllm:generation_tokens_total", 0)),
                prompt_tokens=int(d.get("vllm:prompt_tokens_total", 0)))


def arm(name):
    p = D / f"{name}.jsonl"
    if not p.exists():
        return None
    recs = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    tasks = [r for r in recs if "task" in r and "output_tokens" in r]
    summ = next((r for r in recs if r.get("summary")), {})
    errors = [r for r in recs if "error" in r and "task" not in r and not r.get("log")]
    rows = [row for t in tasks for row in t["rows"]]
    ttft = [row["ttft_s"] for row in rows if row.get("ttft_s") is not None]
    out = sum(t["output_tokens"] for t in tasks)
    think = sum(t.get("reasoning_tokens") or 0 for t in tasks)
    dec_s = sum(t["decode_s"] for t in tasks)
    per_client = {}
    for t in tasks:
        c = per_client.setdefault(t["client"], [0, 0.0])
        c[0] += t["output_tokens"]; c[1] += t["decode_s"]
    return dict(tasks=len(tasks), requests=len(rows), out=out, think_per_task=round(think / len(tasks)) if tasks else None,
                think_share=round(think / out, 3) if out else None,
                decode_tok_s=round(out / dec_s, 1) if dec_s else None,
                wall_s=round(summ.get("wall_s") or sum(t["wall_s"] for t in tasks), 1),
                aggregate_tok_s=summ.get("aggregate_tok_s"),
                per_client_tok_s=[round(v[0] / v[1], 1) for _, v in sorted(per_client.items())],
                ttft_mean=round(statistics.mean(ttft), 2) if ttft else None,
                ttft_median=round(statistics.median(ttft), 2) if ttft else None,
                ttft_max=round(max(ttft), 2) if ttft else None,
                length_stops=sum(t.get("length_stops", 0) for t in tasks),
                tool_calls=sum(t.get("tool_calls", 0) for t in tasks),
                session_sha=(summ.get("sha256") or "")[:12], task_sha=[t["sha256"][:12] for t in tasks],
                errors=len(errors) + len(summ.get("errors") or []))


names = [p.name[:-6] for p in sorted(D.glob("*.jsonl"), key=lambda p: p.stat().st_mtime)]
for n in names:
    if n == "edits6":
        for line in (D / "edits6.jsonl").read_text().splitlines():
            w = json.loads(line)
            rows = w.get("rows") or []
            firsts = sorted(round(r.get("first_s") or 0, 2) for r in rows)
            print(json.dumps(dict(arm=n, wave=w.get("wave"), firsts=firsts,
                                  **{k: w[k] for k in w if k not in ("rows", "wave")}, spec=spec(n))))
        continue
    print(json.dumps(dict(arm=n, **(arm(n) or {}), spec=spec(n))))
