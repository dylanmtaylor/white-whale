"""r80: lane-stream check of an nsys light capture of a DS4_PROMPT_LANES=2 pair window (sqlite export).
Per device: kernels per stream (count, busy ms) in the capture. Lane windows = maximal intervals in which the two
most kernel-heavy non-legacy streams of device 0 (lanes A and B; blocking streams) run kernels, split at gaps > 20 ms.
Inside each window: kernels per stream on both devices, legacy-stream kernels (must be 0: a lane-B launch that reached
stream 0 would show up here), and the overlap of lane A and lane B kernel time (both busy) vs either busy.
usage: nsys_lanes.py <capture.sqlite>"""
import sqlite3, sys
from collections import defaultdict
db = sqlite3.connect(sys.argv[1])
k = db.execute("select deviceId, streamId, start, end from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
legacy = {r[0] for r in db.execute("select distinct streamId from CUPTI_ACTIVITY_KIND_KERNEL where streamId = 7")} or {7}
per = defaultdict(lambda: [0, 0.0])
for d, s, a, b in k: per[(d, s)][0] += 1; per[(d, s)][1] += (b - a) / 1e6
print("kernels per (device, stream): count, busy ms")
for key in sorted(per): print(f"  dev {key[0]} stream {key[1]:>4}: {per[key][0]:6d} {per[key][1]:9.1f}")
devs = sorted({d for d, *_ in k})
lanes = {}
for d in devs:
    cand = sorted(((v[1], s) for (dd, s), v in per.items() if dd == d and s not in legacy), reverse=True)[:2]
    lanes[d] = sorted(s for _, s in cand)
print("lane streams (two busiest non-legacy streams) per device:", lanes)
ev = sorted((a, b) for d, s, a, b in k if d == devs[0] and s in lanes[devs[0]])
wins = []
for a, b in ev:
    if wins and a - wins[-1][1] <= 20e6: wins[-1][1] = max(wins[-1][1], b)
    else: wins.append([a, b])
print(f"lane windows on device {devs[0]}: {len(wins)}")
def union(iv):
    iv = sorted(iv); t = 0; cur = None
    for a, b in iv:
        if cur and a <= cur[1]: cur[1] = max(cur[1], b)
        else:
            if cur: t += cur[1] - cur[0]
            cur = [a, b]
    return t + (cur[1] - cur[0] if cur else 0)
def inter(x, y):
    x = sorted(x); y = sorted(y); i = j = 0; t = 0
    def merge(v):
        out = []
        for a, b in v:
            if out and a <= out[-1][1]: out[-1][1] = max(out[-1][1], b)
            else: out.append([a, b])
        return out
    x = merge(x); y = merge(y)
    while i < len(x) and j < len(y):
        a = max(x[i][0], y[j][0]); b = min(x[i][1], y[j][1])
        if b > a: t += b - a
        if x[i][1] < y[j][1]: i += 1
        else: j += 1
    return t
tot_leg = 0
for w0, w1 in wins:
    inside = [(d, s, a, b) for d, s, a, b in k if a >= w0 and b <= w1]
    cnt = defaultdict(int)
    for d, s, *_ in inside: cnt[(d, s)] += 1
    leg = sum(v for (d, s), v in cnt.items() if s in legacy); tot_leg += leg
    ov = []
    for d in devs:
        A = [(a, b) for dd, s, a, b in inside if dd == d and s == lanes[d][0]]
        B = [(a, b) for dd, s, a, b in inside if dd == d and s == lanes[d][1]]
        ov.append(f"dev{d} lanes {len(A)}/{len(B)} kernels, both-busy {inter(A, B) / 1e6:.1f} ms of either-busy {union(A + B) / 1e6:.1f} ms")
    print(f"window {(w1 - w0) / 1e6:8.1f} ms: legacy-stream kernels {leg}; " + "; ".join(ov))
print(f"legacy-stream kernels inside lane windows: {tot_leg}")
