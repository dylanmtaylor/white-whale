#!/usr/bin/env python3
"""usage: nsys_expert_balance.py <sqlite> [--layers] [--json OUT]

Decode expert-parallel balance of a WW_NVTX=1 capture (`nsys export --type sqlite`): for every target MoE layer pass
(one engine-thread NVTX `moe` range), how the routed expert jobs split between the two GPUs, how long each GPU's expert
chain runs, which GPU finishes last, and the hop-poll spin each GPU spends in that layer. Standard library only; opens
the export read-only. Written for docs/notes/expert-balance-2026-12-12.md.

DEFINITIONS
  pass      kernels launched (CUPTI runtime correlation) from the engine thread inside one `moe` range.
  owner     the device that runs the layer's `finish` (the rank-order combine); the other device is the peer.
  jobs      gridY of the gate/up `project` launch (gridX 36): one job per distinct routed expert on that device.
  chain     rotate_input, project (gate/up), prepare_down, project (down), rotate_output on one device: the expert
            pass proper. `chain ms` is the sum of its kernel durations, `end` its last kernel end.
  lag       end(peer chain) - end(owner chain): > 0 when the owner's combine waits for the peer.
  idle      |end0 - end1|: the time one GPU's expert chain is still running after the other's has ended.
  spin      hop_poll_kernel time launched in the pass, per device (waiting, not work).
Figures are traced ms per step unless stated. Steps are device-0 `gather_embed` launches.
"""
import bisect
import collections
import json
import sqlite3
import statistics
import sys

args = [a for a in sys.argv[1:] if not a.startswith("--")]
if not args:
    sys.exit(__doc__)
LAYERS = "--layers" in sys.argv
OUT = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
if OUT in args:
    args.remove(OUT)
db = sqlite3.connect(f"file:{args[0]}?mode=ro", uri=True)
names = dict(db.execute("select id, value from StringIds"))
rt = {}
for s, c, g in db.execute("select start, correlationId, globalTid from CUPTI_ACTIVITY_KIND_RUNTIME"):
    if c not in rt or s < rt[c][0]:
        rt[c] = (s, g)
main = collections.Counter(g for _, g in rt.values()).most_common(1)[0][0]
nv = db.execute("""select start, end, coalesce(text, (select value from StringIds where id = textId)), globalTid
                   from NVTX_EVENTS where end is not null and eventType = 59""").fetchall()
moe = sorted((s, e) for s, e, t, g in nv if t == "moe" and g == main)
starts = [s for s, _ in moe]
K = db.execute("""select start, end, deviceId, shortName, correlationId, gridX, gridY
                  from CUPTI_ACTIVITY_KIND_KERNEL order by start""").fetchall()
devs = sorted({k[2] for k in K})
ge = sorted(rt[k[4]][0] for k in K if names[k[3]] == "gather_embed" and k[2] == devs[0] and k[4] in rt)
steps = len(ge)
CHAIN = {"rotate_input", "project", "prepare_down", "rotate_output"}

passes = collections.defaultdict(list)
for k in K:
    c = k[4]
    if c not in rt or rt[c][1] != main:
        continue
    t = rt[c][0]
    j = bisect.bisect_right(starts, t) - 1
    if j >= 0 and t <= moe[j][1]:
        passes[j].append(k)


def layer_index(j):
    """Index of range j among the `moe` ranges of its step (0 = first target layer of the step)."""
    s = moe[j][0]
    i = bisect.bisect_right(ge, s) - 1
    if i < 0:
        return None
    return j - bisect.bisect_left(starts, ge[i])


rows = []
for j, ks in sorted(passes.items()):
    owner = next((k[2] for k in ks if names[k[3]] == "finish"), None)
    if owner is None:
        continue
    peer = [d for d in devs if d != owner][0]
    r = {"layer": layer_index(j), "owner": owner}
    ok = True
    for role, d in (("o", owner), ("p", peer)):
        ch = [k for k in ks if k[2] == d and names[k[3]] in CHAIN]
        gu = [k for k in ch if names[k[3]] == "project" and k[5] == 36]
        if not ch or not gu:
            ok = False
            break
        r[f"jobs_{role}"] = gu[0][6]
        r[f"ms_{role}"] = sum(k[1] - k[0] for k in ch) / 1e6
        r[f"start_{role}"] = min(k[0] for k in ch)
        r[f"end_{role}"] = max(k[1] for k in ch)
        r[f"spin_{role}"] = sum(k[1] - k[0] for k in ks if k[2] == d and names[k[3]] == "hop_poll_kernel") / 1e6
    if not ok or r["layer"] is None:
        continue
    r["lag"] = (r["end_p"] - r["end_o"]) / 1e6
    r["start_lag"] = (r["start_p"] - r["start_o"]) / 1e6
    rows.append(r)

n = len(rows)
per_step = lambda x: x / steps
print(f"{args[0]}: {steps} steps, {n} target MoE passes with both chains ({n / steps:.1f} per step)")
tot = lambda key: sum(r[key] for r in rows)
print(f"expert chain ms per step: owner {per_step(tot('ms_o')):.3f}, peer {per_step(tot('ms_p')):.3f}")
d0 = sum(r["ms_o"] if r["owner"] == devs[0] else r["ms_p"] for r in rows)
d1 = sum(r["ms_p"] if r["owner"] == devs[0] else r["ms_o"] for r in rows)
j0 = sum(r["jobs_o"] if r["owner"] == devs[0] else r["jobs_p"] for r in rows)
j1 = sum(r["jobs_p"] if r["owner"] == devs[0] else r["jobs_o"] for r in rows)
print(f"by device: dev{devs[0]} {per_step(d0):.3f} ms, {per_step(j0):.1f} jobs; dev{devs[1]} {per_step(d1):.3f} ms, "
      f"{per_step(j1):.1f} jobs")
print(f"jobs per pass: owner {tot('jobs_o') / n:.2f}, peer {tot('jobs_p') / n:.2f}")
idle = [abs(r["lag"]) for r in rows]
print(f"|end0 - end1| per pass: mean {statistics.mean(idle) * 1e3:.1f} us, median {statistics.median(idle) * 1e3:.1f} us,"
      f" sum {per_step(sum(idle)):.3f} ms per step")
srt = sorted(idle)
pct = lambda p: srt[int(p * (len(srt) - 1))] * 1e3
print(f"|end0 - end1| percentiles us: p10 {pct(.1):.1f}, p50 {pct(.5):.1f}, p90 {pct(.9):.1f}, p99 {pct(.99):.1f}")
by_layer = collections.defaultdict(float)
for r in rows:
    by_layer[r["layer"]] += abs(r["lag"])
ranked = sorted(by_layer.values(), reverse=True)
print(f"share of |end0 - end1| in the 5 / 10 worst layers: {100 * sum(ranked[:5]) / sum(ranked):.1f} % / "
      f"{100 * sum(ranked[:10]) / sum(ranked):.1f} % (uniform: {500 / len(ranked):.1f} % / {1000 / len(ranked):.1f} %)")
late_p = sum(1 for r in rows if r["lag"] > 0)
print(f"peer chain ends last in {100 * late_p / n:.1f} % of passes; owner-wait (lag > 0) "
      f"{per_step(sum(max(r['lag'], 0) for r in rows)):.3f} ms per step, peer-first "
      f"{per_step(sum(max(-r['lag'], 0) for r in rows)):.3f} ms per step")
print(f"peer chain starts after the owner's by {statistics.mean(r['start_lag'] for r in rows) * 1e3:.1f} us mean")
print(f"hop_poll spin in MoE passes: owner {per_step(tot('spin_o')):.3f}, peer {per_step(tot('spin_p')):.3f} ms per step")
dj = [r["jobs_o"] - r["jobs_p"] for r in rows]
print(f"job difference owner - peer: mean {statistics.mean(dj):+.2f}, sd {statistics.pstdev(dj):.2f}, "
      f"|d| mean {statistics.mean(abs(x) for x in dj):.2f}")
hist = collections.Counter(min(abs(x), 10) for x in dj)
print("|jobs_o - jobs_p| histogram (10 = 10+): " + ", ".join(f"{k}:{100 * v / n:.1f}%" for k, v in sorted(hist.items())))

# Job-time model from the trace: chain ms as a function of jobs on a device.
by_jobs = collections.defaultdict(list)
for r in rows:
    by_jobs[r["jobs_o"]].append(r["ms_o"])
    by_jobs[r["jobs_p"]].append(r["ms_p"])
model = {j: statistics.median(v) for j, v in by_jobs.items() if len(v) >= 5}
print("chain ms by jobs (median): " + ", ".join(f"{j}:{model[j] * 1e3:.0f}us" for j in sorted(model)))

# Per layer: systematic (mean) versus per-step (sd) job imbalance.
lay = collections.defaultdict(list)
for r in rows:
    lay[r["layer"]].append(r)
sys_sq = rnd_sq = 0.0
for l, rs in lay.items():
    d = [r["jobs_o"] - r["jobs_p"] for r in rs]
    sys_sq += statistics.mean(d) ** 2 * len(rs)
    rnd_sq += statistics.pvariance(d) * len(rs)
print(f"job-difference variance split: systematic per layer {sys_sq / n:.2f} jobs^2, per step {rnd_sq / n:.2f} jobs^2 "
      f"({100 * sys_sq / max(sys_sq + rnd_sq, 1e-9):.1f} % systematic)")
if LAYERS:
    print("layer owner  n   jobs_o jobs_p  d_mean d_sd  ms_o   ms_p   |lag|us lag>0%  spin_o spin_p (us per pass)")
    for l in sorted(lay):
        rs = lay[l]
        d = [r["jobs_o"] - r["jobs_p"] for r in rs]
        print(f"{l:5d} dev{rs[0]['owner']} {len(rs):4d} {statistics.mean(r['jobs_o'] for r in rs):6.2f} "
              f"{statistics.mean(r['jobs_p'] for r in rs):6.2f} {statistics.mean(d):+6.2f} {statistics.pstdev(d):5.2f} "
              f"{statistics.mean(r['ms_o'] for r in rs) * 1e3:6.1f} {statistics.mean(r['ms_p'] for r in rs) * 1e3:6.1f} "
              f"{statistics.mean(abs(r['lag']) for r in rs) * 1e3:7.1f} "
              f"{100 * sum(r['lag'] > 0 for r in rs) / len(rs):6.1f} "
              f"{statistics.mean(r['spin_o'] for r in rs) * 1e3:6.1f} {statistics.mean(r['spin_p'] for r in rs) * 1e3:6.1f}")
if OUT:
    json.dump({"steps": steps, "passes": [{k: v for k, v in r.items() if k not in ("start_o", "start_p", "end_o", "end_p")}
                                          for r in rows]}, open(OUT, "w"))
