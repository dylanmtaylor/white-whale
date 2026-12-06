"""Summarise F9 arms (decode graphs stage B/C, 2026-12-06; from e0-r68c-c1 and f1-f3 summarize.py).
Usage: python3 -I summarize.py <dir> <label>...
Per arm: prime s and hash; C6 404k (median upstream / whole-wave of measured waves, hashes vs A1, DS4_STEP_TIMING means in
the C6 window); C1 404k (median upstream, waves, decode spans, batch_steps per wave and step ms = mean measured decode span /
steps per wave, tokens per step); 25k C6 mean and signature; decode_expert_fills per phase; free-VRAM minima per phase;
decode_graph counters per phase; prefill-timing decode-window phase means inside the C1 window (DS4_DECODE_PHASE_WINDOW)."""
import gzip, json, re, sys
from datetime import datetime
from pathlib import Path
from statistics import median, mean
d = Path(sys.argv[1])
PRIME = ["1aaacc0f", "8f09b580", "5d7f1662", "88a83d2a", "5ce94bd7", "a104425f"]
A1 = ["330a1176", "61e41661", "206acbcb", "c9d782ad", "5030dfb0", "185f7089"]
def lines(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip().startswith("{")] if p.exists() else []
def stamp(m, key):
    x = re.search(rf"^{key} (\S+)$", m, re.M) or re.search(rf"{key}=\S+(?: \S+=\S+)* (\S+T\S+)", m)
    return datetime.fromisoformat(x.group(1)) if x else None
def mj(label, phase):
    try:
        return json.loads((d / f"{label}.metrics-{phase}.json").read_text())
    except Exception:
        return {}
def waves(rows, n):
    allw = [r for r in rows if "aggregate_decode_tok_s" in r]; meas = [r for r in allw if not r["warmup"]]
    if not meas:
        return None
    return {"median_up": round(median(r["aggregate_decode_tok_s"] for r in meas), 1),
            "median_wall": round(median(r["wall_tok_s"] for r in meas), 1),
            "waves_up": [round(r["aggregate_decode_tok_s"], 1) for r in allw],
            "decode_span_s": [round(r["decode_span_s"], 3) for r in allw],
            "hash_A1": f"{sum(1 for r in allw for i, x in enumerate(r['rows']) if x['sha256'][:8] == A1[i])}/{n * len(allw)}"}
for label in sys.argv[2:]:
    m = (d / f"{label}.meta").read_text() if (d / f"{label}.meta").exists() else ""
    out = {"label": label}
    a = re.search(r"args=(.*)", m); out["args"] = a.group(1).replace("DS4_MOE_STATS=0 ", "") if a else ""
    pr = lines(d / f"{label}.prime.jsonl")
    if pr:
        out["prime_s"] = round(pr[0]["seconds"], 1); out["prime_hash_ok"] = [r["sha256"][:8] for r in pr[0]["rows"]] == PRIME
    ts = {k: stamp(m, k) for k in ("boot_start", "serving", "phase_prime", "phase_coding", "phase_c1", "phase_final25k", "phase_final")}
    if ts["boot_start"] and ts["serving"]:
        out["boot_s"] = round((ts["serving"] - ts["boot_start"]).total_seconds())
    order = sorted([(t, k[6:]) for k, t in ts.items() if k.startswith("phase_") and t and k != "phase_final"])
    wins = []; prev = (ts["serving"], "serving")
    for t, k in order:
        wins.append(({"final25k": "25k"}.get(k, k), prev[0], t, prev[1], k)); prev = (t, k)
    c6 = waves(lines(d / f"{label}.jsonl"), 6)
    if c6: out["c6"] = c6
    c1 = waves(lines(d / f"{label}-c1.jsonl"), 1)
    def ctr(p0, p1, x):
        a, b = (mj(label, p0) if p0 != "serving" else {}), mj(label, p1)
        return (b.get(x) or 0) - (a.get(x) or 0)
    for name, t0, t1, p0, p1 in wins:
        out.setdefault("counters", {})[name] = {x: ctr(p0, p1, x) for x in ("batch_steps", "multi_decode_steps", "requests_started", "prefix_reused_tokens", "processed_tokens")}
        a, b = (mj(label, p0) if p0 != "serving" else {}), mj(label, p1)
        fa = (a.get("decode_arena") or {}).get("decode_expert_fills"); fb = (b.get("decode_arena") or {}).get("decode_expert_fills")
        if fb is not None:
            out.setdefault("fills", {})[name] = fb - (fa or 0)
        ga, gb = a.get("decode_graph") or {}, b.get("decode_graph") or {}
        if gb:
            g = {k: (gb.get(k) or 0) - (ga.get(k) or 0) for k in ("graph_replays", "graph_captures", "real_rows", "padded_rows", "table_uploads", "routes_verified", "routes_mismatched")}
            g["replays_by_segment"] = {k: v - (ga.get("replays_by_segment") or {}).get(k, 0) for k, v in (gb.get("replays_by_segment") or {}).items()}
            g["fallbacks"] = {k: v - (ga.get("graph_fallbacks") or {}).get(k, 0) for k, v in (gb.get("graph_fallbacks") or {}).items() if v - (ga.get("graph_fallbacks") or {}).get(k, 0)}
            g["graphs_held"] = gb.get("graphs")
            out.setdefault("graph", {})[name] = g
    if c1:
        bs = out.get("counters", {}).get("c1", {}).get("batch_steps")
        nw = len(c1["waves_up"])
        if bs:
            spw = bs / nw; c1["steps_per_wave"] = round(spw, 1); c1["tokens_per_step"] = round(768 / spw, 2)
            meas = c1["decode_span_s"][1:]
            c1["step_ms"] = round(mean(meas) / spw * 1000, 2)
        out["c1"] = c1
    e = lines(d / f"{label}-c6-25k-c6.jsonl"); em = [r for r in e if not r.get("warmup") and "shared_tok_s" in r]
    if em:
        out["25k_mean"] = round(mean(r["shared_tok_s"] for r in em), 1); out["25k_waves"] = [round(r["shared_tok_s"]) for r in e]
        out["25k_sig"] = "".join(x.get("content_sha256", "")[:2] + x.get("reasoning_sha256", "")[:2] for r in e for x in r.get("rows", []))
    mf = mj(label, "final")
    if mf.get("decode_graph"):
        g = mf["decode_graph"]; out["graph_final"] = {k: g.get(k) for k in ("mode", "disabled", "graphs", "nodes_by_segment", "graph_captures", "graph_replays")}
    vp = d / f"{label}.vram"
    if vp.exists() and ts["serving"]:
        mins = {}
        for line in vp.read_text().splitlines():
            parts = line.split(" ", 1)
            if len(parts) < 2: continue
            t = datetime.fromisoformat(f"{ts['serving'].date()}T{parts[0]}").replace(tzinfo=ts["serving"].tzinfo)
            for name, t0, t1, _, _ in wins:
                if t0 and t1 and t0 <= t <= t1:
                    for idx, free in re.findall(r"(\d+), (\d+)", parts[1]):
                        mins[(name, idx)] = min(mins.get((name, idx), 1 << 30), int(free))
        out["vram_min"] = {f"{a}:{b}": v for (a, b), v in sorted(mins.items())}
    lp = d / f"{label}.server.log.gz"
    if lp.exists():
        st = {}; pw = {}
        for l in gzip.open(lp, "rt", errors="replace"):
            if not l[:4].isdigit() or ("step-timing" not in l and "decode-window" not in l):
                continue
            t = datetime.fromisoformat(l.split()[0][:26] + "+00:00")
            for name, t0, t1, _, _ in wins:
                if t0 and t1 and t0 <= t <= t1:
                    kv = {k: float(v) for k, v in re.findall(r"(\w+)=([\d.]+)", l)}
                    (st if "step-timing" in l else pw).setdefault(name, []).append(kv)
        for name, v in st.items():
            out.setdefault("step_timing", {})[name] = {k: round(mean(x.get(k, 0) for x in v), 2) for k in ("sessions", "draft_width", "draft_ms", "forward_ms", "finish_ms")} | {"n": len(v)}
        for name, v in pw.items():
            keys = [k for k in v[0] if k.endswith("_ms") and not k.endswith("x1000_ms") and not k.endswith("_sum_ms")]
            steps = sum(x.get("steps", 0) for x in v)
            if steps:
                out.setdefault("phase_per_step", {})[name] = {"windows": len(v), "steps": int(steps)} | {k[:-3]: round(sum(x.get(k, 0) for x in v) / steps, 3) for k in keys if sum(x.get(k, 0) for x in v) / steps >= 0.05}
    for k in ("cores_copied", "fatal_lines", "moe_oom_retry_lines", "exhausted", "xid_before", "xid_after", "hang", "client_rc"):
        x = re.search(rf"{k}=(\S+)", m)
        if x: out.setdefault("faults", {})[k] = x.group(1)
    print(json.dumps(out))
