#!/usr/bin/env python3
"""usage: s_table.py <S runs dir>: session AB forward-progress stress (plan decode-fuse.md step 1b, gates S1-S5).
Per hold C6 run (c6-<i>-<F|X>): waves, row hashes vs A1, aggregate tok/s, the step-time ring sampled every 2 s
(/metrics step_time_ms: p50 / p95 / max of the last 256 steps; /metrics has no p99, so the tail is read as the
distribution of the sampled window p95s and the maxima), hop_fusion timeouts / order violations and decode_fuse
deltas."""
import json, pathlib, statistics as st, sys
D = pathlib.Path(sys.argv[1])
A1 = ["330a1176", "61e41661", "206acbcb", "c9d782ad", "5030dfb0", "185f7089"]


def lines(p):
    return [json.loads(x) for x in open(p) if x.strip().startswith("{")]


def met(tag, when):
    try:
        return json.load(open(D / f"metrics-{tag}-{when}.json"))
    except (OSError, ValueError):
        return {}


def q(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(round(p * (len(v) - 1))))] if v else None


print("| Run | Waves | Rows = A1 | Aggregate tok/s (mean of measured) | Window p50 (median) | Window p95: median / 95th pct / max | Window max: median / max | Mean step (median) | Hist >50 ms | Timeouts | Violations | Fused steps | saved/step prep / hop / entry |")
print("|---|---:|---|---:|---:|---|---|---:|---:|---:|---:|---:|---|")
for p in sorted(D.glob("c6-*.jsonl")):
    t = p.stem
    w = [x for x in lines(p) if "wave" in x]
    meas = [x for x in w if not x.get("warmup")]
    ok = all([r["sha256"][:8] for r in x["rows"]] == A1 for x in w)
    agg = st.mean(x["aggregate_decode_tok_s"] for x in meas) if meas else 0
    smp = [x for x in lines(D / f"samples-{t}.jsonl") if x.get("st") and x["st"].get("p95") is not None and (x.get("active") or 0) > 0]
    p50 = [x["st"]["p50"] for x in smp]; p95 = [x["st"]["p95"] for x in smp]; mx = [x["st"]["max"] for x in smp]; mean = [x["st"]["mean"] for x in smp]
    a, b = met(t, "before"), met(t, "after")
    ha = ((a.get("step_time_ms") or {}).get("histogram") or {}).get("counts") or []
    hb = ((b.get("step_time_ms") or {}).get("histogram") or {}).get("counts") or []
    hist = [y - x for x, y in zip(ha, hb)]
    d = lambda k: (b.get(k) or 0) - (a.get(k) or 0)
    fs = d("decode_fuse_steps")
    per = " / ".join(f"{d(f'decode_fuse_{g}_launches') / fs:.1f}" if fs else "0" for g in ("prep", "hop", "entry"))
    print(f"| {t} | {len(w)} | {'yes' if ok else 'NO'} | {agg:.1f} | {st.median(p50) if p50 else 0:.2f} | "
          f"{st.median(p95) if p95 else 0:.2f} / {q(p95, .95) or 0:.2f} / {max(p95) if p95 else 0:.2f} | "
          f"{st.median(mx) if mx else 0:.2f} / {max(mx) if mx else 0:.2f} | {st.median(mean) if mean else 0:.2f} | "
          f"{sum(hist[4:]) if hist else '?'} of {sum(hist) if hist else '?'} | {d('hop_fusion_timeouts')} | {d('hop_fusion_order_violations')} | {fs} | {per} |")
for name in ("metrics-hold-start.json", "metrics-end.json"):
    try:
        m = json.load(open(D / name))
        print(name, {k: v for k, v in m.items() if k.startswith(("hop_fusion_timeouts", "hop_fusion_order", "decode_fuse_"))})
    except (OSError, ValueError):
        pass
