"""Summarise e0-r68c-c1 arms. Usage: python3 -I summarize.py <dir> <label>...
Native arms (kind c1/nsys/trace): prime, C1 404k and C6 404k (median upstream / whole-wave of measured waves 1-6,
per-wave rates, TTFT of each wave), coding hash identity vs the vllm-gap A1 hashes, 25k C1, and per phase window
(c1, coding, 25k): DS4_STEP_TIMING means, target decode passes (`moe pass=target`, rows <= 256) and uploads per
pass, speculative rounds / proposed / accepted per source, arena v2 counter deltas and free-VRAM minima.
vLLM arms (label starting with V): per phase (c1, c6) median rates, per-wave, TTFT, DSpark drafts / accepted per
draft, steps per sequence and step time (decode span / steps per sequence), 25k C1 mean."""
import gzip, json, re, sys
from datetime import datetime
from pathlib import Path
from statistics import median, mean

d = Path(sys.argv[1])
A1 = ["330a1176", "61e41661", "206acbcb", "c9d782ad", "5030dfb0", "185f7089"]
PRIME = ["1aaacc0f", "8f09b580", "5d7f1662", "88a83d2a", "5ce94bd7", "a104425f"]
def lines(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip().startswith("{")] if p.exists() else []
def stamp(m, key):
    x = re.search(rf"^{key}\S* (\S+T\S+)", m, re.M) or re.search(rf"^{key}\S*=\S+(?: \S+=\S+)* (\S+T\S+)", m, re.M)
    return datetime.fromisoformat(x.group(1)) if x else None
def waves_summary(rows, n_clients):
    meas = [r for r in rows if "aggregate_decode_tok_s" in r and not r["warmup"]]
    allw = [r for r in rows if "aggregate_decode_tok_s" in r]
    if not meas:
        return None
    out = {"median_up": round(median(r["aggregate_decode_tok_s"] for r in meas), 1),
           "median_wall": round(median(r["wall_tok_s"] for r in meas), 1),
           "waves_up": [round(r["aggregate_decode_tok_s"], 1) for r in allw],
           "ttft_s": [round(median(x["first_s"] for x in r["rows"]), 2) for r in allw],
           "decode_span_s": [round(r["decode_span_s"], 2) for r in allw],
           "hashes": [[x["sha256"][:8] for x in r["rows"]] for r in allw]}
    out["hash_A1"] = f"{sum(1 for r in allw for i, x in enumerate(r['rows']) if x['sha256'][:8] == A1[i])}/{n_clients * len(allw)}"
    if "dspark" in allw[0]:
        ds = [r["dspark"] for r in meas]
        out["dspark_accepted_per_draft"] = round(mean(x["accepted_per_draft"] for x in ds), 3)
        out["dspark_acceptance_rate"] = round(mean(x["acceptance_rate"] for x in ds), 3)
        steps = [r["dspark"]["drafts"] / n_clients for r in meas]
        out["steps_per_seq"] = round(mean(steps), 1)
        out["tokens_per_step_per_seq"] = round(mean((r["dspark"]["accepted_tokens"] + r["dspark"]["drafts"]) / r["dspark"]["drafts"] for r in meas), 2)
        out["step_ms"] = round(mean(r["decode_span_s"] / s * 1000 for r, s in zip(meas, steps)), 1)
    return out
for label in sys.argv[2:]:
    m = (d / f"{label}.meta").read_text() if (d / f"{label}.meta").exists() else ""
    out = {"label": label}
    if label.startswith("V"):
        for ph, n in (("prime", 6), ("c1", 1), ("c6", 6)):
            s = waves_summary(lines(d / f"{label}-{ph}.jsonl"), n)
            if s:
                out[ph] = s
        e = lines(d / f"{label}-25k-c1.jsonl")
        em = [r for r in e if not r["warmup"]]
        if em:
            out["25k_c1_shared_mean"] = round(mean(r["shared_tok_s"] for r in em), 1)
            out["25k_c1_waves"] = [round(r["shared_tok_s"], 1) for r in e]
            out["25k_c1_ttft_s"] = [round(r["rows"][0]["first_s"], 2) for r in e]
        print(json.dumps(out)); continue
    pr = lines(d / f"{label}.prime.jsonl")
    if pr:
        out["prime_s"] = round(pr[0]["seconds"], 1)
        out["prime_hash_ok"] = [r["sha256"][:8] for r in pr[0]["rows"]] == PRIME
    for ph, f, n in (("c1", "-c1", 1), ("coding", "", 6)):
        s = waves_summary(lines(d / f"{label}{f}.jsonl"), n)
        if s:
            out[ph] = s
    e = lines(d / f"{label}-25k-c1.jsonl")
    em = [r for r in e if not r["warmup"]]
    if em:
        out["25k_c1_shared_mean"] = round(mean(r["shared_tok_s"] for r in em), 1)
        out["25k_c1_waves"] = [round(r["shared_tok_s"], 1) for r in e]
        out["25k_c1_ttft_s"] = [round(r["rows"][0]["first_s"], 2) for r in e]
    tb, ts_, tp, t1, tc, tf = (stamp(m, k) for k in ("boot_start", "serving", "phase_prime", "phase_c1", "phase_coding", "phase_final"))
    if tb and ts_:
        out["boot_s"] = round((ts_ - tb).total_seconds())
    def mj(phase):
        try:
            return json.loads((d / f"{label}.metrics-{phase}.json").read_text())
        except Exception:
            return {}
    # windows between consecutive phase stamps, in recorded order (N1: prime, c1, coding, final; N2: prime, coding, c1, final)
    marks = sorted([(t, n) for n, t in (("prime", tp), ("c1", t1), ("coding", tc), ("final", tf)) if t])
    wins = [("25k" if n1 == "final" else n1, a, b, n0, n1) for (a, n0), (b, n1) in zip(marks, marks[1:])]
    keys = ("hits", "grows", "fallbacks", "oversize", "foreign_thread", "disabled_steps", "survivors", "consolidations")
    def k(mm, x): return ((mm.get("decode_arena_v2") or {}).get("arena_v2_" + x, 0)) or 0
    mf = mj("final")
    a2 = mf.get("decode_arena_v2")
    if a2:
        out["arena2"] = {"high_water_MiB": round(k(mf, "high_water") / 2**20),
                         "dev": [{x: round((dv.get(x) or 0) / 2**20, 1) for x in ("arena_v2_high_water", "arena_v2_live_high_water", "arena_v2_last_step_high_water")} | {"steps": dv.get("steps")} for dv in a2.get("devices", [])],
                         "classes": {c["class"]: {"allocs": c.get("allocs"), "fallbacks": c.get("fallbacks"), "max_step_live_MiB": round((c.get("max_step_live_bytes") or 0) / 2**20, 1), "last_step_allocs": c.get("last_step_allocs")} for c in a2.get("classes", [])}}
        for name, t0, t1_, p0, p1 in wins:
            m0, m1 = mj(p0), mj(p1)
            if m0 and m1:
                out["arena2"][name] = {x: k(m1, x) - k(m0, x) for x in keys}
    for name, t0, t1_, p0, p1 in wins:
        m0, m1 = mj(p0), mj(p1)
        if m0 and m1:
            out[f"counters_{name}"] = {x: m1.get(x, 0) - m0.get(x, 0) for x in ("batch_steps", "multi_decode_steps", "six_target_passes", "requests_started", "prefix_reused_tokens")}
    # VRAM minima per window
    vp = d / f"{label}.vram"
    if vp.exists() and ts_:
        mins = {}
        for line in vp.read_text().splitlines():
            parts = line.split(" ", 1)
            if len(parts) < 2: continue
            t = datetime.fromisoformat(f"{ts_.date()}T{parts[0]}").replace(tzinfo=ts_.tzinfo)
            for name, t0, t1_ in [("prime", ts_, tp)] + [(w[0], w[1], w[2]) for w in wins]:
                if t0 and t1_ and t0 <= t <= t1_:
                    for idx, free in re.findall(r"(\d+), (\d+)", parts[1]):
                        mins[(name, idx)] = min(mins.get((name, idx), 1 << 30), int(free))
        out["vram_min"] = {f"{a}:{b}": v for (a, b), v in sorted(mins.items())}
    lp = d / f"{label}.server.log.gz"
    if lp.exists():
        per = {w[0]: {"st": [], "pass": [], "spec": {}} for w in wins}
        for l in gzip.open(lp, "rt", errors="replace"):
            if not l[:4].isdigit():
                continue
            kind = "st" if "step-timing" in l else "pass" if "moe pass=target" in l else "spec" if "speculative source=" in l else None
            if not kind:
                continue
            t = datetime.fromisoformat(l.split()[0][:26] + "+00:00")
            for name, t0, t1_, _, _ in wins:
                if t0 and t1_ and t0 <= t <= t1_:
                    kv = dict(re.findall(r"(\w+)=([\w.]+)", l))
                    if kind == "spec":
                        s = per[name]["spec"].setdefault(kv["source"], [0, 0, 0])
                        for i, x in enumerate(("rounds", "proposed", "accepted")):
                            s[i] += int(kv[x])
                    elif kind == "pass":
                        if int(kv["rows"]) <= 256:
                            per[name]["pass"].append(kv)
                    else:
                        per[name]["st"].append(kv)
        for name, v in per.items():
            r = {}
            if v["st"]:
                r["step"] = {x: round(mean(float(s[x]) for s in v["st"]), 2) for x in ("sessions", "base_rows", "draft_width", "draft_ms", "forward_ms", "finish_ms")}
                r["step_lines"] = len(v["st"])
            if v["pass"]:
                r["target_passes"] = len(v["pass"])
                r["rows_per_pass"] = round(mean(int(x["rows"]) for x in v["pass"]), 1)
                r["uploads_per_pass"] = round(mean(int(x["expert_uploads"]) for x in v["pass"]), 2)
            if v["spec"]:
                r["spec"] = {s: {"rounds": a, "proposed": b, "accepted": c, "acc_per_round": round(c / a, 2) if a else None, "rate": round(c / b, 3) if b else None} for s, (a, b, c) in v["spec"].items()}
            out[f"win_{name}"] = r
    for x in ("out_of_memory_lines", "moe_oom_retry_lines", "exhausted", "scratch_recovery_lines", "fatal_lines", "cores_copied", "xid_before", "xid_after", "rc"):
        y = re.search(rf"{x}=(\S+)", m)
        if y:
            out[x] = y.group(1)
    print(json.dumps(out))
