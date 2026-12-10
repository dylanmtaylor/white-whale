#!/usr/bin/env python3
"""c_summ.py DIR LABEL...: interleave arms: per-client tok/s, aggregate, TTFT of prefilling requests, counters, hashes."""
import json, sys, gzip, re, statistics as st
D = sys.argv[1]
def q(t, f): t = sorted(t); return t[min(len(t) - 1, int(round(f * (len(t) - 1))))] if t else 0
print("| arm | client tok/s (0/1/2) | mean per client | aggregate tok/s | prefilling requests (≥ 4,096 computed rows) | their mean / p50 / p95 TTFT s | all requests mean TTFT s | interleave rounds / chunks / yields / whole-chunk fallbacks / delay-cap fallbacks / delay s | request lines with interleave | session sha | client hashes |")
print("|---|---|---:|---:|---:|---|---:|---|---:|---|---|")
for L in sys.argv[2:]:
    recs = [json.loads(l) for l in open(f"{D}/{L}.jsonl") if l.strip()]
    s = [r for r in recs if r.get("summary")][-1]
    cs = s.get("clients_summary") or []
    tasks = [r for r in recs if r.get("task") and "rows" in r]
    rows = [x for t in tasks for x in t["rows"]]
    pre = [x["ttft_s"] for x in rows if (x["prompt_tokens"] - (x.get("restored") or 0)) >= 4096]
    m0, m1 = json.load(open(f"{D}/{L}.m0.json")), json.load(open(f"{D}/{L}.m1.json"))
    a, b = m0.get("prefill_interleave") or {}, m1.get("prefill_interleave") or {}
    dl = {k: (b.get(k, 0) or 0) - (a.get(k, 0) or 0) for k in ("rounds", "chunks", "yielded_decode_steps", "fallback_whole_chunks", "fallback_delay_cap", "delay_ms")}
    try:
        log = gzip.open(f"{D}/{L}.engine.log.gz", "rt", errors="replace").read()
        il = len(re.findall(r"interleave_slices=[1-9]", log))
    except Exception:
        il = "–"
    ch = {}
    for t in tasks: ch.setdefault(t.get("client", 0), []).append(t["sha256"][:8])
    print(f"| {L} | {' / '.join(str(c['decode_tok_s']) for c in cs)} | {st.mean(c['decode_tok_s'] for c in cs):.1f} | {s.get('aggregate_tok_s')} | {len(pre)} | "
          f"{(st.mean(pre) if pre else 0):.2f} / {q(pre,.5):.2f} / {q(pre,.95):.2f} | {st.mean(x['ttft_s'] for x in rows):.2f} | "
          f"{dl['rounds']} / {dl['chunks']} / {dl['yielded_decode_steps']} / {dl['fallback_whole_chunks']} / {dl['fallback_delay_cap']} / {dl['delay_ms']/1000:.1f} | {il} | {s['sha256'][:12]} | "
          f"{'; '.join(','.join(v) for k, v in sorted(ch.items()))} |")
