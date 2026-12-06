#!/usr/bin/env python3
"""usage: nsys_wait_split.py <sqlite> [range=res_wait]
What the owner GPU executes while the engine thread blocks in the route read-back (NVTX `res_wait`, DS4_NVTX=1).
For every range instance the owner is the device whose route_topk_kernel ends last inside (or right after) the
range; its time inside the range is split by the NVTX range path at the launch of the kernel or copy running
(moe/res_launch = previous layer's expert pass, attention/attn_q = this layer's attention + indexer, moe = router,
shared expert and peer staging, (no range) = residual / hyper-connection / head between phases), plus idle.
The peer device's busy time inside the same ranges is reported too. Steps are counted from gather_embed."""
import bisect, collections, sqlite3, sys

db = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True); RANGE = sys.argv[2] if len(sys.argv) > 2 else "res_wait"
names = dict(db.execute("select id,value from StringIds"))
steps = max(c for (c,) in db.execute("select count(*) from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.shortName=s.id where s.value='gather_embed' group by deviceId"))
rt = db.execute("select start,end,correlationId,globalTid from CUPTI_ACTIVITY_KIND_RUNTIME").fetchall()
main = collections.Counter(r[3] for r in rt).most_common(1)[0][0]
launch = {}
for s, e, c, g in rt:
    if c not in launch or s < launch[c][0]:
        launch[c] = (s, g)
nv = sorted((s, e, t, g) for s, e, t, g in db.execute(
    "select start,end,coalesce(text,(select value from StringIds where id=textId)),globalTid from NVTX_EVENTS where end is not null and eventType=59"))
by_thread = collections.defaultdict(list)
for s, e, t, g in nv:
    by_thread[g].append((s, e, t))
def path_at(g, t):
    st = [r for r in by_thread.get(g, []) if r[0] <= t <= r[1]]  # small per-thread lists are fine for a 6 s capture
    return "/".join(r[2] for r in sorted(st)) or "(no range)"
ops = []  # (start, end, device, name, corr)
for s, e, d, n, c in db.execute("select start,end,deviceId,shortName,correlationId from CUPTI_ACTIVITY_KIND_KERNEL"):
    ops.append((s, e, d, names[n], c))
for s, e, d, c in db.execute("select start,end,deviceId,correlationId from CUPTI_ACTIVITY_KIND_MEMCPY"):
    ops.append((s, e, d, "(copy)", c))
ops.sort()
# index thread ranges for fast lookup
idx = {g: ([r[0] for r in v], v) for g, v in by_thread.items()}
def path_fast(g, t):
    if g not in idx: return "(no range)"
    starts, v = idx[g]
    i = bisect.bisect_right(starts, t)
    st = [r for r in v[max(0, i - 64):i] if r[1] >= t]
    return "/".join(r[2] for r in st) or "(no range)"
phase = []
for s, e, d, n, c in ops:
    l = launch.get(c)
    p = path_fast(l[1], l[0]) if l else "(no launch)"
    if l and l[1] != main: p = "(other thread) " + p
    phase.append(p)
waits = [(s, e) for s, e, t in by_thread[main] if t == RANGE]
topk = [(e, d) for s, e, d, n, c in ops if n == "route_topk_kernel"]
topk_e = [x[0] for x in topk]
devs = sorted({o[2] for o in ops})
starts = [o[0] for o in ops]
own = collections.Counter(); peer = collections.Counter(); owner_idle = 0.0; total = 0.0
idle_peer = collections.Counter()  # owner-idle time by what the peer runs meanwhile
for ws, we in waits:
    i = bisect.bisect_left(topk_e, ws)
    j = i
    while j + 1 < len(topk) and topk_e[j + 1] <= we + 50_000: j += 1
    if i >= len(topk): continue
    owner = topk[j][1]
    total += we - ws
    # per device: sweep ops overlapping [ws, we], attribute each ns to the first-started op's phase
    k = bisect.bisect_left(starts, ws - 50_000_000)
    for dev in devs:
        segs = []
        for o, p in zip(ops[k:], phase[k:]):
            if o[0] >= we: break
            if o[2] != dev or o[1] <= ws: continue
            segs.append((max(o[0], ws), min(o[1], we), p if o[3] != "(copy)" else "copy: " + p))
        segs.sort(); cur = ws; busy = 0; covered = []
        for s, e, p in segs:
            if e <= cur: continue
            s = max(s, cur)
            (own if dev == owner else peer)[p] += e - s; busy += e - s; cur = e; covered.append((s, e))
        if dev == owner:
            owner_idle += (we - ws) - busy
            gaps, c = [], ws
            for s, e in covered:
                if s > c: gaps.append((c, s))
                c = max(c, e)
            if c < we: gaps.append((c, we))
            owner_gaps = gaps
        else:
            peer_segs = segs
    # owner idle gaps against the peer's activity
    for gs, ge in owner_gaps:
        c = gs
        for s, e, p in peer_segs:
            if e <= c or s >= ge: continue
            if s > c: idle_peer["(peer idle too)"] += s - c
            s2, e2 = max(s, c), min(e, ge)
            if e2 > s2: idle_peer[p] += e2 - s2; c = e2
        if c < ge: idle_peer["(peer idle too)"] += ge - c
print(f"steps={steps}  {RANGE}: {len(waits)/steps:.1f}/step, {total/1e6/steps:.2f} ms/step")
print("owner GPU inside the wait, by NVTX path at launch (ms/step):")
for p, v in own.most_common(12): print(f"   {p[:70]:70} {v/1e6/steps:7.2f}")
print(f"   {'(owner idle)':70} {owner_idle/1e6/steps:7.2f}")
print("owner idle inside the wait, by what the peer runs meanwhile (ms/step):")
for p, v in idle_peer.most_common(8): print(f"   {p[:70]:70} {v/1e6/steps:7.2f}")
print("peer GPU inside the wait (ms/step):")
for p, v in peer.most_common(8): print(f"   {p[:70]:70} {v/1e6/steps:7.2f}")
