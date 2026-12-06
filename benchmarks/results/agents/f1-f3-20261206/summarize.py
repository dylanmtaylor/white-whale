"""Summarise E3/E4 arms (from e0-e2-20261205/summarize.py; adds decode_arena_v2 and homes_threads). Usage: python3 -I summarize.py <dir> <label>...
Per coding arm: prime s and hashes vs the reference, coding median upstream / whole-wave tok/s over the measured waves
(1-6) and hash identity with the vllm-gap A1 run, step-timing and MoE census means inside the coding window, 25k C6
mean of measured waves (1-6) and its hash signature, decode_expert_fills per phase, free-VRAM minima per phase,
OOM / scratch-recovery / fatal lines and Xid."""
import gzip, json, re, sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import median, mean

d = Path(sys.argv[1])
PRIME = ["1aaacc0f", "8f09b580", "5d7f1662", "88a83d2a", "5ce94bd7", "a104425f"]
A1 = ["330a1176", "61e41661", "206acbcb", "c9d782ad", "5030dfb0", "185f7089"]
def lines(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip().startswith("{")] if p.exists() else []
def meta(label):
    return (d / f"{label}.meta").read_text() if (d / f"{label}.meta").exists() else ""
def stamp(m, key):
    x = re.search(rf"{key}\S* (\S+T\S+)", m) or re.search(rf"{key}=\S+(?: \S+=\S+)* (\S+T\S+)", m)
    return datetime.fromisoformat(x.group(1)) if x else None
def fills(label, phase):
    p = d / f"{label}.metrics-{phase}.json"
    try:
        return json.loads(p.read_text()).get("decode_arena", {}).get("decode_expert_fills")
    except Exception:
        return None
def vram_phases(label, edges):
    p = d / f"{label}.vram"
    if not p.exists():
        return {}
    day = edges[0][1].date() if edges and edges[0][1] else None
    out = {}
    for line in p.read_text().splitlines():
        parts = line.split(" ", 1)
        if len(parts) < 2 or not day:
            continue
        t = datetime.fromisoformat(f"{day}T{parts[0]}").replace(tzinfo=edges[0][1].tzinfo)
        ph = None
        for name, t0, t1 in edges:
            if t0 and t1 and t0 <= t <= t1:
                ph = name
        if not ph:
            continue
        for idx, free in re.findall(r"(\d+), (\d+)", parts[1]):
            k = (ph, idx)
            out[k] = min(out.get(k, 1 << 30), int(free))
    res = {}
    for (ph, idx), v in sorted(out.items()):
        res.setdefault(ph, {})[idx] = v
    return res
for label in sys.argv[2:]:
    m = meta(label)
    out = {"label": label}
    a = re.search(r"args=(.*)", m); out["args"] = a.group(1).replace("DS4_MOE_STATS=0 ", "") if a else ""
    pr = lines(d / f"{label}.prime.jsonl")
    if pr:
        out["prime_s"] = round(pr[0]["seconds"], 1)
        out["prime_hash_ok"] = [r["sha256"][:8] for r in pr[0]["rows"]] == PRIME
    waves = [r for r in lines(d / f"{label}.jsonl") if "aggregate_decode_tok_s" in r]
    meas = [r for r in waves if not r["warmup"]]
    if meas:
        out["median_up"] = round(median(r["aggregate_decode_tok_s"] for r in meas), 1)
        out["median_wall"] = round(median(r["wall_tok_s"] for r in meas), 1)
        out["waves_up"] = [round(r["aggregate_decode_tok_s"], 1) for r in waves]
        out["hash_A1"] = f"{sum(1 for r in waves for i, x in enumerate(r['rows']) if x['sha256'][:8] == A1[i])}/{6 * len(waves)}"
    c6 = lines(d / f"{label}-c6-25k-c6.jsonl")
    c6m = [r for r in c6 if not r.get("warmup") and "shared_tok_s" in r]
    if c6m:
        out["c6_mean"] = round(mean(r["shared_tok_s"] for r in c6m), 1)
        out["c6_waves"] = [round(r["shared_tok_s"]) for r in c6]
        out["c6_sig"] = "".join(x.get("content_sha256", "")[:2] + x.get("reasoning_sha256", "")[:2] for r in c6 for x in r.get("rows", []))
    tb, ts_, tp, tc, tf = stamp(m, "boot_start"), stamp(m, "serving"), stamp(m, "phase_prime"), stamp(m, "phase_coding"), stamp(m, "phase_final")
    if tb and ts_:
        out["boot_s"] = round((ts_ - tb).total_seconds())
    f0, f1, f2 = fills(label, "prime"), fills(label, "coding"), fills(label, "final")
    if f0 is not None and f1 is not None:
        out["fills_coding"] = f1 - f0
        if f2 is not None:
            out["fills_25k"] = f2 - f1

    def mj(phase):
        try:
            return json.loads((d / f"{label}.metrics-{phase}.json").read_text())
        except Exception:
            return {}
    mp, mc, mf = mj("prime"), mj("coding"), mj("final")
    a2 = mf.get("decode_arena_v2")
    if a2:
        keys = ("hits", "grows", "fallbacks", "oversize", "foreign_thread", "disabled_steps", "survivors", "consolidations")
        def k(m, x): return (m.get("decode_arena_v2") or {}).get("arena_v2_" + x, 0) or 0
        out["arena2"] = {"enabled": a2.get("enabled"), "bytes_MiB": round(k(mf, "bytes") / 2**20), "high_water_MiB": round(k(mf, "high_water") / 2**20),
                         "dev_high_water_MiB": [round((x.get("arena_v2_high_water") or 0) / 2**20) for x in a2.get("devices", [])],
                         "coding": {x: k(mc, x) - k(mp, x) for x in keys}, "25k": {x: k(mf, x) - k(mc, x) for x in keys}, "total": {x: k(mf, x) for x in keys},
                         "classes": {c.get("class", c.get("name", "?")): {"allocs": c.get("allocs"), "fallbacks": c.get("fallbacks"), "max_step_live_MiB": round((c.get("max_step_live_bytes") or 0) / 2**20, 1)} for c in a2.get("classes", [])}}
    dm = mf.get("decode_moe")
    if dm:
        def g(m, x): return (m.get("decode_moe") or {}).get(x, 0) or 0
        out["decode_moe"] = {"path": dm.get("path"), **{p: {x: g(b, x) - g(a, x) for x in ("resident_nowait_layers", "resident_nowait_fixup_layers", "resident_wait_layers")} for p, a, b in (("coding", mp, mc), ("25k", mc, mf))},
                             "total": {x: g(mf, x) for x in ("resident_nowait_layers", "resident_nowait_fixup_layers", "resident_wait_layers")}}
    def blk(name, keys):
        b = mf.get(name)
        if not b:
            return None
        def g(mm, x): return (mm.get(name) or {}).get(x, 0) or 0
        o = {k: v for k, v in b.items() if k not in keys}
        o.update({p: {x: g(bb, x) - g(aa, x) for x in keys} for p, aa, bb in (("prime", {}, mp), ("coding", mp, mc), ("25k", mc, mf))})
        return o
    r = blk("peer_output_ring", ("hits", "grows", "fallbacks", "slot_waits", "releases", "stale_marks_cleared"))
    if r:
        out["ring"] = r
    mi = blk("meminfo_cache", ("queries_skipped", "queries_real", "compared", "compared_cross_step", "invalidations", "resync_races"))
    if mi:
        for p, aa, bb in (("prime", {}, mp), ("coding", mp, mc), ("25k", mc, mf)):
            ra = (aa.get("meminfo_cache") or {}).get("real_by_reason") or [0] * 8
            rb = (bb.get("meminfo_cache") or {}).get("real_by_reason") or [0] * 8
            mi[p]["real_by_reason"] = [y - x for x, y in zip(ra, rb)]
            q = mi[p]["queries_skipped"] + mi[p]["queries_real"]
            mi[p]["skip_share"] = round(mi[p]["queries_skipped"] / q, 3) if q else None
        out["meminfo"] = mi
    ht = mf.get("homes_threads")
    if ht:
        out["homes_threads"] = ht
    out["vram_min"] = vram_phases(label, [("prime", ts_, tp), ("coding", tp, tc), ("25k", tc, tf)])
    lp = d / f"{label}.server.log.gz"
    if lp.exists() and tp and tc:
        st, cen = [], {"draft": [], "verify": []}
        for l in gzip.open(lp, "rt", errors="replace"):
            if not l[:4].isdigit():
                continue
            if "step-timing" not in l and "moe pass=" not in l:
                continue
            t = datetime.fromisoformat(l.split()[0][:26] + "+00:00")
            if not (tp <= t <= tc):
                continue
            kv = dict(re.findall(r"(\w+)=([\d.]+)", l))
            if "step-timing" in l:
                st.append(kv)
            else:
                k = re.search(r"pass=(\w+)", l).group(1)
                if k in cen:
                    cen[k].append(kv)
        if st:
            out["step"] = {k: round(mean(float(s[k]) for s in st), 2) for k in ("sessions", "draft_width", "draft_ms", "forward_ms", "finish_ms")}
        for k, v in cen.items():
            if v:
                out[f"{k}_pass"] = {"n": len(v), "uploads": round(mean(float(x["expert_uploads"]) for x in v), 2),
                                    "uploads_sum": int(sum(float(x["expert_uploads"]) for x in v)),
                                    "draft_slots": round(mean(float(x["draft_slots"]) for x in v)),
                                    "peer_draft_slots": round(mean(float(x["peer_draft_slots"]) for x in v)),
                                    "full_slots": round(mean(float(x["full_slots"]) for x in v)),
                                    "peer_full_slots": round(mean(float(x["peer_full_slots"]) for x in v))}
    for k in ("out_of_memory_lines", "moe_oom_retry_lines", "exhausted", "scratch_recovery_lines", "fatal_lines", "cores_copied", "xid_before", "xid_after", "rc"):
        x = re.search(rf"{k}=(\S+)", m)
        if x:
            out[k] = x.group(1)
    print(json.dumps(out))
