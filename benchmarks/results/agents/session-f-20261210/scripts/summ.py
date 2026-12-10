#!/usr/bin/env python3
"""summ.py DIR [labels...]: one markdown row per app_arm pass: summary + spec_sampling /metrics deltas (adaptive counters)."""
import json, sys, glob, os
D = sys.argv[1]
labels = sys.argv[2:] or sorted({os.path.basename(f)[:-6] for f in glob.glob(D + "/*.jsonl")})
def g(m, *ks):
    for k in ks:
        m = (m or {}).get(k) if isinstance(m, dict) else None
    return m or 0
print("| arm | decode tok/s | tok/step | acc / prop per step | think tok/s | vis tok/s | out tok | wall/task s | len stops | tool calls | ss steps | ss acc/prop | ss acc rate | adaptive argmax / sampled (share) | fallback_resamples | sha |")
print("|" + "---|" * 16)
for L in labels:
    try:
        recs = [json.loads(l) for l in open(f"{D}/{L}.jsonl") if l.strip()]
        s = [r for r in recs if r.get("summary")][-1]
        tasks = [r for r in recs if r.get("task") and not r.get("summary") and "wall_s" in r]
        m0, m1 = json.load(open(f"{D}/{L}.m0.json")), json.load(open(f"{D}/{L}.m1.json"))
    except Exception as e:
        print(f"| {L} | missing ({e}) |"); continue
    d = lambda *ks: g(m1, *ks) - g(m0, *ks)
    seg = s.get("segments") or {}
    ls = sum(t.get("length_stops", 0) for t in tasks)
    wt = sum(t["wall_s"] for t in tasks) / len(tasks) if tasks else 0
    ssp, ssa = d("spec_sampling", "proposed"), d("spec_sampling", "accepted")
    am, sm = d("spec_sampling", "adaptive_argmax_positions"), d("spec_sampling", "adaptive_sampled_positions")
    sh = f"{am / (am + sm):.3f}" if am + sm else "–"
    print(f"| {L} | {s.get('decode_tok_s')} | {s.get('tokens_per_step')} | {s.get('accepted_per_step')} / {s.get('proposed_per_step')} | "
          f"{seg.get('thinking_tok_s')} | {seg.get('visible_tok_s')} | {s.get('output_tokens')} | {wt:.1f} | {ls} | {s.get('tool_calls')} | "
          f"{d('spec_sampling','steps')} | {ssa}/{ssp} | {(ssa / ssp if ssp else 0):.3f} | {am} / {sm} ({sh}) | {d('spec_sampling','fallback_resamples')} | {(s.get('sha256') or '')[:12]} |")
