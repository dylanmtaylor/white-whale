"""r73 (2026-12-07): adds per-phase upload_stream_* / split_argmax_* deltas and meminfo_cache query deltas (key r73).\nr70 (2026-12-06): adds per-phase hop_fusion_* deltas, prompt_buffer_release deltas (passes, releasing_passes,
failures, released bytes per class) and free VRAM samples right after the prime (at the prime stamp, then +10 / +30 / +60 s).
From: Summarise R3-4a DS4_SPEC_K_SOLO arms (2026-12-06; from the R3-1 summarize.py; adds spec_k_solo_steps /
spec_k_multi_steps deltas and solo share per phase, and the per-request solo_rounds / solo_proposed / solo_accepted sums). Adds per-phase speculation statistics
from the per-request `speculative source=... rounds proposed accepted` lines (learned / lookup) and, for C1, verification
rows per step = (proposed learned + proposed lookup + steps) / steps.
Usage: python3 -I summarize.py <dir> <label>...
Per arm: prime s and hash; C6 404k (median upstream / whole-wave of measured waves, hashes vs A1, DS4_STEP_TIMING means in
the C6 window); C1 404k (median upstream, waves, decode spans, batch_steps per wave and step ms = mean measured decode span /
steps per wave, tokens per step); 25k C6 mean and signature; decode_expert_fills per phase; free-VRAM minima per phase;
cp_index and decode_moe counter deltas per phase; prefill-timing decode-window phase means inside the C1 window (DS4_DECODE_PHASE_WINDOW)."""
import gzip, json, re, sys
from datetime import datetime, timedelta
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
        out.setdefault("counters", {})[name] = {x: ctr(p0, p1, x) for x in ("batch_steps", "multi_decode_steps", "requests_started", "prefix_reused_tokens", "processed_tokens", "spec_k_solo_steps", "spec_k_multi_steps")}
        cc = out["counters"][name]
        if cc["spec_k_solo_steps"] + cc["spec_k_multi_steps"]:
            cc["solo_share"] = round(cc["spec_k_solo_steps"] / (cc["spec_k_solo_steps"] + cc["spec_k_multi_steps"]), 4)
        a, b = (mj(label, p0) if p0 != "serving" else {}), mj(label, p1)
        fa = (a.get("decode_arena") or {}).get("decode_expert_fills"); fb = (b.get("decode_arena") or {}).get("decode_expert_fills")
        if fb is not None:
            out.setdefault("fills", {})[name] = fb - (fa or 0)
        ca, cb = a.get("cp_index") or {}, b.get("cp_index") or {}
        if cb:
            c = {k: v - (ca.get(k) or 0) for k, v in cb.items() if k not in ("shard_bytes", "link_bytes")}
            c["shard_bytes"] = cb.get("shard_bytes"); c["link_bytes"] = cb.get("link_bytes")
            out.setdefault("cp_index", {})[name] = c
        hf = {k: (b.get(k) or 0) - (a.get(k) or 0) for k in b if k.startswith("hop_fusion") and isinstance(b.get(k), (int, float)) and k != "hop_fusion_enabled"}
        if hf:
            out.setdefault("hop_fusion", {})[name] = {k[11:]: round(v, 1) for k, v in hf.items()}
        pa, pb_ = a.get("prompt_buffer_release") or {}, b.get("prompt_buffer_release") or {}
        if pb_:
            r = {k: pb_.get(k, 0) - (pa.get(k) or 0) for k in ("passes", "releasing_passes", "failures")}
            ra, rb = pa.get("released_bytes") or {}, pb_.get("released_bytes") or {}
            r["released_mib"] = {k: round((v - (ra.get(k) or 0)) / 2**20) for k, v in rb.items()}
            out.setdefault("pbr", {})[name] = r
        # r73: per-phase deltas of upload_stream_* / split_argmax_* and meminfo_cache queries
        r73 = {k: (b.get(k) or 0) - (a.get(k) or 0) for k in b if (k.startswith("upload_stream_") or k.startswith("split_argmax_")) and isinstance(b.get(k), (int, float))}
        mia, mib = a.get("meminfo_cache") or {}, b.get("meminfo_cache") or {}
        if mib:
            r73.update({f"mi_{k}": (mib.get(k) or 0) - (mia.get(k) or 0) for k in ("queries_skipped", "queries_real", "prequery_skipped_router_ready", "prequery_not_needed")})
            ra, rb = mia.get("real_by_reason") or [0] * len(mib.get("real_by_reason") or []), mib.get("real_by_reason") or []
            r73["mi_real_by_reason"] = [y - x for x, y in zip(ra, rb)]
            sk, re_ = r73["mi_queries_skipped"], r73["mi_queries_real"]
            r73["mi_skip_share"] = round(sk / (sk + re_), 3) if sk + re_ else None
        if r73:
            out.setdefault("r73", {})[name] = r73
        da, db = a.get("decode_moe") or {}, b.get("decode_moe") or {}
        if db:
            dd = {k: v - (da.get(k) or 0) for k, v in db.items() if isinstance(v, int)}
            if dd.get("resident_nowait_layers"):
                dd["fixup_share"] = round(dd.get("resident_nowait_fixup_layers", 0) / dd["resident_nowait_layers"], 4)
            out.setdefault("decode_moe", {})[name] = dd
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
        tp = ts.get("phase_prime")
        if tp:
            post = {}
            for line in vp.read_text().splitlines():
                parts = line.split(" ", 1)
                if len(parts) < 2: continue
                t = datetime.fromisoformat(f"{ts['serving'].date()}T{parts[0]}").replace(tzinfo=ts["serving"].tzinfo)
                for off in (0, 10, 30, 60):
                    if off not in post and t >= tp + timedelta(seconds=off):
                        post[off] = " ".join(f"{i}:{f}" for i, f in re.findall(r"(\d+), (\d+)", parts[1]))
            out["vram_after_prime"] = {f"+{k}s": v for k, v in sorted(post.items())}
    lp = d / f"{label}.server.log.gz"
    if lp.exists():
        st = {}; pw = {}
        for l in gzip.open(lp, "rt", errors="replace"):
            if l[:4].isdigit() and "speculative source=" in l:
                t = datetime.fromisoformat(l.split()[0][:26] + "+00:00")
                src = re.search(r"source=(\w+) rounds=(\d+) proposed=(\d+) accepted=(\d+)", l)
                for name, t0, t1, _, _ in wins:
                    # phase stamps are truncated to the second: a request ending in the previous phase's last
                    # second would land here, and no request of a phase finishes within 1 s of its start.
                    if src and t0 and t1 and t0 + timedelta(seconds=1) < t <= t1 + timedelta(seconds=1):
                        c = out.setdefault("spec", {}).setdefault(name, {}).setdefault(src.group(1), [0, 0, 0])
                        for i in range(3): c[i] += int(src.group(i + 2))
                        so = re.search(r"solo_rounds=(\d+) solo_proposed=(\d+) solo_accepted=(\d+)", l)
                        if so and src.group(1) == "learned":
                            c = out.setdefault("solo", {}).setdefault(name, [0, 0, 0, 0])
                            for i in range(3): c[i] += int(so.group(i + 1))
                            c[3] += int(src.group(2))
                continue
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
    for name, v in out.get("spec", {}).items():
        for src, (r, p, a) in list(v.items()):
            v[src] = {"rounds": r, "proposed": p, "accepted": a, "proposed_per_round": round(p / r, 2) if r else None,
                      "accepted_per_round": round(a / r, 2) if r else None, "acceptance": round(a / p, 3) if p else None}
    sc = out.get("spec", {}).get("c1"); bs = out.get("counters", {}).get("c1", {}).get("batch_steps")
    if sc and bs:
        prop = sum(x["proposed"] for x in sc.values()); acc = sum(x["accepted"] for x in sc.values())
        out["c1"]["verify_rows_per_step"] = round((prop + bs) / bs, 2); out["c1"]["spec_accepted_per_step"] = round(acc / bs, 2)
    for k in ("cores_copied", "fatal_lines", "moe_oom_retry_lines", "exhausted", "xid_before", "xid_after", "hang", "client_rc"):
        x = re.search(rf"{k}=(\S+)", m)
        if x: out.setdefault("faults", {})[k] = x.group(1)
    print(json.dumps(out))
