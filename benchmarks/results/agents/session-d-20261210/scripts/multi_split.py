#!/usr/bin/env python3
"""Session D multi-session split (multi-session-50k note §3, M1/M3). Usage: multi_split.py DIR LABEL...
Per run: per-client tok/s and hashes; per request bins by mean number of other decoders (tok/s, tokens per step,
ms per step = decode_s / decode steps, prefill-overlap share); /metrics deltas (multi-step phase split from
step_timing, expert cache misses, spec K steps); step-timing log windows bucketed by mean sessions."""
import gzip, json, re, sys
from pathlib import Path
EXPERT_BYTES = 13_315_584  # one routed expert (r73 roofline)
DT = 0.01

def load(path):
    tasks, summ = [], None
    for l in open(path):
        r = json.loads(l)
        if r.get("summary"): summ = r
        elif "task" in r and "rows" in r: tasks.append(r)
    return tasks, summ

def delta(m0, m1, *path):
    a, b = m0, m1
    for p in path: a, b = (a or {}).get(p), (b or {}).get(p)
    return (b or 0) - (a or 0)

def opened(path):
    path = Path(path)
    if not path.exists() and Path(str(path) + ".gz").exists():
        return gzip.open(str(path) + ".gz", "rt", errors="replace")
    return open(path, errors="replace")

def spec_lines(log):
    """(unix end time, rounds) per request from the engine's `speculative source=` lines (learned + lookup of one request
    are printed together at its end)."""
    from datetime import datetime
    rx = re.compile(r"^(\S+) speculative source=(\w+) rounds=(\d+)")
    ev = []
    for line in opened(log):
        m = rx.match(line)
        if not m: continue
        ts = datetime.fromisoformat(m.group(1)[:26].rstrip("Z") + "+00:00").timestamp()
        if ev and m.group(2) != "learned" and ts - ev[-1][0] < 0.01: ev[-1][1] += int(m.group(3))
        else: ev.append([ts, int(m.group(3))])
    return ev

def bins(tasks, log=None):
    ev = spec_lines(log) if log and (log.exists() or Path(str(log) + ".gz").exists()) else []
    used = set()
    reqs = []
    for t in tasks:
        for row in t["rows"]:
            if row.get("began") is None or row.get("ttft_s") is None: continue
            steps = (row.get("thinking_steps") or 0) + (row.get("visible_steps") or 0)
            if not steps and ev:  # C > 1: rounds of the log line printed closest to the request's end
                j = min((i for i in range(len(ev)) if i not in used), key=lambda i: abs(ev[i][0] - row["end"]), default=None)
                if j is not None and abs(ev[j][0] - row["end"]) < 1.0: used.add(j); steps = ev[j][1]
            reqs.append(dict(c=t.get("client", 0), b=row["began"], f=row["began"] + row["ttft_s"], e=row["end"],
                             out=row["output_tokens"], dec=row["decode_s"], steps=steps))
    ncl = 1 + max(r["c"] for r in reqs); t0 = min(r["b"] for r in reqs)
    n = int((max(r["e"] for r in reqs) - t0) / DT) + 1
    dec = [bytearray(n) for _ in range(ncl)]; pre = [bytearray(n) for _ in range(ncl)]
    for r in reqs:
        for i in range(int((r["b"] - t0) / DT), int((r["f"] - t0) / DT)): pre[r["c"]][i] = 1
        for i in range(int((r["f"] - t0) / DT), int((r["e"] - t0) / DT)): dec[r["c"]][i] = 1
    out, out0 = {}, {}
    for r in reqs:
        a, b = int((r["f"] - t0) / DT), int((r["e"] - t0) / DT)
        if b - a < 300 or not r["steps"]: continue
        oth = [k for k in range(ncl) if k != r["c"]]
        od = sum(sum(dec[k][a:b]) for k in oth) / (b - a)
        op = sum(1 for i in range(a, b) if any(pre[k][i] for k in oth)) / (b - a)
        for o in (out, out0) if r["c"] == 0 else (out,):
            s = o.setdefault(round(od * 2) / 2, dict(n=0, dec=0.0, out=0, steps=0, ov=0.0))
            s["n"] += 1; s["dec"] += r["dec"]; s["out"] += r["out"]; s["steps"] += r["steps"]; s["ov"] += op * r["dec"]
    fmt = lambda out: {k: dict(requests=v["n"], decode_s=round(v["dec"], 1), tok_s=round(v["out"] / v["dec"], 1),
                    tok_per_step=round(v["out"] / v["steps"], 3), ms_per_step=round(1000 * v["dec"] / v["steps"], 2),
                    prefill_overlap=round(v["ov"] / v["dec"], 3)) for k, v in sorted(out.items())}
    return dict(all=fmt(out), client0=fmt(out0))

def steplines(log):
    rx = re.compile(r"step-timing steps=256 sessions=([\d.]+) base_rows=([\d.]+) draft_width=([\d.]+) draft_ms=([\d.]+) forward_ms=([\d.]+) finish_ms=([\d.]+)")
    b = {}
    for m in rx.finditer(opened(log).read()):
        s, rows, w, d, f, fi = map(float, m.groups())
        k = "2" if s < 2.5 else "3" if s < 3.5 else "4+"
        x = b.setdefault(k, [0, 0, 0, 0, 0, 0, 0]); x[0] += 1
        for i, v in enumerate((s, rows, w, d, f, fi)): x[i + 1] += v
    return {k: dict(windows=v[0], sessions=round(v[1] / v[0], 2), base_rows=round(v[2] / v[0], 1),
                    draft_width=round(v[3] / v[0], 1), draft_ms=round(v[4] / v[0], 2), forward_ms=round(v[5] / v[0], 2),
                    finish_ms=round(v[6] / v[0], 2), step_ms=round((v[4] + v[5] + v[6]) / v[0], 2)) for k, v in sorted(b.items())}

def run(d, label):
    tasks, summ = load(d / f"{label}.jsonl")
    m0, m1 = json.load(open(d / f"{label}.m0.json")), json.load(open(d / f"{label}.m1.json"))
    st = {k: delta(m0, m1, "step_timing", k) for k in ("steps", "draft_ms_sum", "forward_ms_sum", "finish_ms_sum", "sessions_sum", "rows_sum", "draft_tokens_sum")}
    n = st["steps"] or 1
    misses = delta(m0, m1, "expert_cache", "misses"); hits = delta(m0, m1, "expert_cache", "hits")
    bsteps = delta(m0, m1, "batch_steps")
    res = dict(
        label=label,
        clients={str(t.get("client", 0)) + ":" + t["task"]: dict(tok_s=t["decode_tok_s"], tok_step=t.get("tokens_per_step"), sha=t["sha256"][:12]) for t in tasks},
        per_client_tok_s={c: round(sum(t["output_tokens"] for t in tasks if t.get("client", 0) == c) / sum(t["decode_s"] for t in tasks if t.get("client", 0) == c), 1) for c in sorted({t.get("client", 0) for t in tasks})},
        summary={k: (summ or {}).get(k) for k in ("sha256", "decode_tok_s", "aggregate_tok_s", "tokens_per_step", "output_tokens", "wall_s")},
        multi_steps=dict(steps=st["steps"], sessions=round(st["sessions_sum"] / n, 2), base_rows=round(st["rows_sum"] / n, 2),
                         draft_tokens=round(st["draft_tokens_sum"] / n, 2), draft_ms=round(st["draft_ms_sum"] / n, 2),
                         forward_ms=round(st["forward_ms_sum"] / n, 2), finish_ms=round(st["finish_ms_sum"] / n, 2)),
        metrics=dict(batch_steps=bsteps, multi_decode_steps=delta(m0, m1, "multi_decode_steps"),
                     spec_k_solo_steps=delta(m0, m1, "spec_k_solo_steps"), spec_k_multi_steps=delta(m0, m1, "spec_k_multi_steps"),
                     generated=delta(m0, m1, "generated_tokens"), draft_proposed=delta(m0, m1, "draft_proposed"),
                     draft_accepted=delta(m0, m1, "draft_accepted"), expert_hits=hits, expert_misses=misses,
                     expert_fetch_gib=round(misses * EXPERT_BYTES / 2**30, 2),
                     fetch_mib_per_step=round(misses * EXPERT_BYTES / 2**20 / max(1, bsteps), 2),
                     lookups_per_step=round((hits + misses) / max(1, bsteps), 1)),
        bins=bins(tasks, d / f"{label}.server.log"))
    log = d / f"{label}.server.log"
    if log.exists() or Path(str(log) + ".gz").exists(): res["step_timing_windows"] = steplines(log)
    return res

if __name__ == "__main__":
    d = Path(sys.argv[1])
    for label in sys.argv[2:]:
        print(json.dumps(run(d, label), indent=1))
