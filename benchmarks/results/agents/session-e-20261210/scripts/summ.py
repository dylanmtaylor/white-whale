#!/usr/bin/env python3
"""summ.py DIR [labels...]: one markdown row per app_arm pass (summary + /metrics deltas + engine log counts)."""
import json, sys, glob, os, re
D = sys.argv[1]
labels = sys.argv[2:] or sorted({os.path.basename(f)[:-6] for f in glob.glob(D + "/*.jsonl")})
def g(m, *ks):
    for k in ks:
        m = (m or {}).get(k) if isinstance(m, dict) else None
    return m or 0
print("| arm | decode tok/s | tok/step | acc/prop per step | think tok/s | vis tok/s | think share | out tok | reasoning tok | wall s | wall/task s | len stops | tool calls | tool errs | req err Δ | 5xx Δ | ss steps | ss acc/prop | sa typ_steps | sa acc/prop | sa typical_acc | sa exact_fb | boundary_cuts | DSML lines | sha |")
print("|" + "---|" * 25)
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
    log = open(f"{D}/{L}.engine.log", errors="replace").read() if os.path.exists(f"{D}/{L}.engine.log") else ""
    cuts = sum(int(x) for x in re.findall(r"boundary_cuts=(\d+)", log))
    dsml = len([l for l in log.splitlines() if "DSML" in l])
    ls = sum(t.get("length_stops", 0) for t in tasks)
    wt = sum(t["wall_s"] for t in tasks) / len(tasks) if tasks else 0
    sap, saa = d("spec_accept", "proposed"), d("spec_accept", "accepted")
    ssp, ssa = d("spec_sampling", "proposed"), d("spec_sampling", "accepted")
    print(f"| {L} | {s.get('decode_tok_s')} | {s.get('tokens_per_step')} | {s.get('accepted_per_step')} / {s.get('proposed_per_step')} | "
          f"{seg.get('thinking_tok_s')} | {seg.get('visible_tok_s')} | {s.get('thinking_share')} | {s.get('output_tokens')} | {s.get('reasoning_tokens')} | "
          f"{s.get('wall_s')} | {wt:.1f} | {ls} | {s.get('tool_calls')} | {s.get('tool_call_errors')} | {d('request_errors','total')} | {d('errors','http_5xx')} | "
          f"{d('spec_sampling','steps')} | {ssa}/{ssp} | {d('spec_accept','typical_steps')} | {saa}/{sap} | {d('spec_accept','typical_accepted')} | {d('spec_accept','exact_fallbacks')} | "
          f"{cuts} | {dsml} | {(s.get('sha256') or '')[:12]} |")
