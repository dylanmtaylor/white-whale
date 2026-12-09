#!/usr/bin/env python3
"""usage: nsys_graph_gate.py <sqlite>
F9 gating measurement (decode graphs stage B/C, docs/notes/decode-graph-stage-bc-2026-12-06.md §7) from a WW_NVTX=1 capture.
Per decode step (steps = gather_embed launches per device), on the engine thread's NVTX ranges:
  - attention   : the per-layer `attention` range (head + body + tail of the eager path)
  - expand gap  : from the end of `attention` to the start of the next `moe` (expand_prepare(ffn), Engram gather, prepare)
  - moe entry   : from the start of `moe` to the start of its first `res_wait` (router GEMM, top-k, shared expert,
                  peer staging launches: the stage A FFN entry plus PeerWork::begin)
  - res_wait    : the route read-back wait
  - other       : the remainder of the step window
reports wall time and the time BOTH GPUs are idle (no kernel and no memcpy on either device) inside each, per step.
The idle inside attention + expand gap + moe entry is what =2 can remove (host issuing launches while neither GPU runs)."""
import bisect, collections, sqlite3, sys
db = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
names = dict(db.execute("select id,value from StringIds"))
ge = [r for r in db.execute("select start,deviceId from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.shortName=s.id where s.value='gather_embed'")]
per_dev = collections.Counter(d for _, d in ge)
steps = max(per_dev.values())
rt = db.execute("select globalTid from CUPTI_ACTIVITY_KIND_RUNTIME").fetchall()
main = collections.Counter(r[0] for r in rt).most_common(1)[0][0]
nv = sorted((s, e, t) for s, e, t, g in db.execute(
    "select start,end,coalesce(text,(select value from StringIds where id=textId)),globalTid from NVTX_EVENTS where end is not null and eventType=59") if g == main)
busy = sorted([(s, e) for s, e in db.execute("select start,end from CUPTI_ACTIVITY_KIND_KERNEL")] +
              [(s, e) for s, e in db.execute("select start,end from CUPTI_ACTIVITY_KIND_MEMCPY")] +
              [(s, e) for s, e in db.execute("select start,end from CUPTI_ACTIVITY_KIND_MEMSET")])
merged = []
for s, e in busy:
    if merged and s <= merged[-1][1]:
        if e > merged[-1][1]: merged[-1][1] = e
    else:
        merged.append([s, e])
def merge(xs):
    out = []
    for s, e in sorted(xs):
        if out and s <= out[-1][1]:
            if e > out[-1][1]: out[-1][1] = e
        else:
            out.append([s, e])
    return out, [m[0] for m in out]
def dev_ops(dv):
    q = "select start,end from {} where deviceId=?"
    return [tuple(r) for t in ("CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET") for r in db.execute(q.format(t), (dv,))]
DEVS = sorted(per_dev)
M = {None: merge(busy)} | {dv: merge(dev_ops(dv)) for dv in DEVS}
def busy_in(a, b, dv=None):
    merged, ms = M[dv]
    i = max(0, bisect.bisect_right(ms, a) - 1); t = 0
    while i < len(merged) and merged[i][0] < b:
        s, e = merged[i]; t += max(0, min(e, b) - max(s, a)); i += 1
    return t
att = [(s, e) for s, e, t in nv if t == "attention"]
moe = [(s, e) for s, e, t in nv if t == "moe"]
rw = [(s, e) for s, e, t in nv if t == "res_wait"]
rws = [s for s, _ in rw]
ms_moe = [s for s, _ in moe]
win0 = min(s for s, _ in ge); win1 = max(e for _, e in merged)
tot = collections.Counter()
def add(k, a, b):
    if b > a:
        tot[k + "_wall"] += b - a; tot[k + "_idle"] += (b - a) - busy_in(a, b)
        for dv in DEVS:
            tot[f"{k}_idle{dv}"] += (b - a) - busy_in(a, b, dv)
for s, e in att:
    add("attention", s, e)
    j = bisect.bisect_left(ms_moe, e)
    if j < len(moe) and moe[j][0] - e < 50e6:
        add("expand_gap", e, moe[j][0])
for s, e in moe:
    j = bisect.bisect_left(rws, s)
    if j < len(rw) and rw[j][0] < e:
        add("moe_entry", s, rw[j][0])
for s, e in rw:
    add("res_wait", s, e)
add("window", win0, win1)
n = steps
print(f"steps {n} (gather_embed per device {dict(per_dev)}), attention ranges {len(att)} ({len(att)/n:.1f}/step), moe {len(moe)}, res_wait {len(rw)}")
print(f"{'segment':12} {'wall ms/step':>13} {'both-idle ms/step':>18}" + "".join(f" {'dev' + str(dv) + ' idle':>10}" for dv in DEVS))
for k in ("attention", "expand_gap", "moe_entry", "res_wait", "window"):
    print(f"{k:12} {tot[k+'_wall']/1e6/n:13.2f} {tot[k+'_idle']/1e6/n:18.2f}" + "".join(f" {tot[f'{k}_idle{dv}']/1e6/n:10.2f}" for dv in DEVS))
g = sum(tot[k + "_idle"] for k in ("attention", "expand_gap", "moe_entry")) / 1e6 / n
print(f"graph-addressable both-idle (attention + expand gap + moe entry): {g:.2f} ms/step")
print(f"window both-idle {tot['window_idle']/1e6/n:.2f} ms/step of {tot['window_wall']/1e6/n:.2f}")
