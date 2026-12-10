#!/usr/bin/env python3
import json, sys, glob, os
D = sys.argv[1]
labels = sys.argv[2:] or sorted({os.path.basename(f)[:-6] for f in glob.glob(D + "/*.jsonl")})
print("| arm | decode tok/s | wall/agg tok/s | tok/step | acc/prop per step (log) | think | out tok | ss steps | ss acc/prop | ss acc ratio | resid/steps | fallback | draft ms/step | fwd ms/step | sha |")
print("|---|---:|---:|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|")
for L in labels:
    try:
        recs = [json.loads(l) for l in open(f"{D}/{L}.jsonl") if l.strip()]
        s = [r for r in recs if r.get("summary")][-1]
        m0, m1 = json.load(open(f"{D}/{L}.m0.json")), json.load(open(f"{D}/{L}.m1.json"))
    except Exception as e:
        print(f"| {L} | missing ({e}) |"); continue
    ss = {k: (m1.get("spec_sampling") or {}).get(k, 0) - (m0.get("spec_sampling") or {}).get(k, 0)
          for k in ("steps", "proposed", "accepted", "residual_resamples", "fallback_resamples")}
    st = {k: (m1.get("step_timing") or {}).get(k, 0) - (m0.get("step_timing") or {}).get(k, 0)
          for k in ("steps", "draft_ms_sum", "forward_ms_sum")}
    n = st["steps"] or 0
    agg = s.get("aggregate_tok_s") or s.get("wall_tok_s")
    print(f"| {L} | {s.get('decode_tok_s')} | {agg} | {s.get('tokens_per_step')} | {s.get('accepted_per_step')} / {s.get('proposed_per_step')} | "
          f"{s.get('thinking_share')} | {s.get('output_tokens')} | {ss['steps']} | {ss['accepted']} / {ss['proposed']} | "
          f"{ss['accepted']/ss['proposed'] if ss['proposed'] else 0:.3f} | {ss['residual_resamples']/ss['steps'] if ss['steps'] else 0:.3f} | {ss['fallback_resamples']} | "
          f"{st['draft_ms_sum']/n if n else 0:.2f} ({n}) | {st['forward_ms_sum']/n if n else 0:.2f} | {(s.get('sha256') or '')[:12]} |")
