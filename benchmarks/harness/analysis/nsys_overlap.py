#!/usr/bin/env python3
"""usage: nsys_overlap.py <sqlite>

Two-GPU concurrency of a WW_NVTX=1 decode capture (light trace, `nsys export --type sqlite`): per step, how long both
GPUs run real work, how long only one does, and how long neither does, plus the kernel families that run while the
other GPU has no work. Standard library only; opens the export read-only.

DEFINITIONS
  step    device-0 `gather_embed` start to the last one in the capture, divided by the step count (the same step
          definition as nsys_idle_ledger.py).
  work    any kernel except `hop_poll_kernel` (a poller spins while it waits for the other GPU, so it is waiting,
          not work). Copies and memsets are not work.
  alone   time when a kernel runs on one device and no work runs on the other, charged to that kernel's family
          (families from nsys_families.py; unmatched kernels by name). Overlapping kernels on one device each get
          the full alone interval, so the family column can exceed the device's alone total slightly.
Figures are traced ms per step. Written for docs/notes/planning-gap-ledger-2026-12-12.md.
"""
import collections
import pathlib
import re
import sqlite3
import sys

if len(sys.argv) != 2 or sys.argv[1].startswith("-"):
    sys.exit(__doc__)
src = (pathlib.Path(__file__).resolve().parent / "nsys_families.py").read_text()
block = src[src.index("FAMILIES = ["):src.index("fam_re =")]
ns = {}
exec(block, ns)
FAMILIES = [(f, re.compile(p)) for f, p in ns["FAMILIES"]]


def family(name):
    for f, r in FAMILIES:
        if r.search(name):
            return f
    return name


def union(intervals):
    out = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def length(intervals):
    return sum(e - s for s, e in intervals)


def intersect(a, b):
    i = j = 0
    out = []
    while i < len(a) and j < len(b):
        s, e = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if s < e:
            out.append([s, e])
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


db = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
names = dict(db.execute("select id, value from StringIds"))
K = db.execute("select start, end, deviceId, shortName from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
devs = sorted({k[2] for k in K})
if len(devs) != 2:
    sys.exit(f"expected two devices, found {devs}")
starts = [k[0] for k in K if names[k[3]] == "gather_embed" and k[2] == devs[0]]
t0, t1 = starts[0], starts[-1]
steps = len(starts) - 1
ms = lambda ns_: ns_ / 1e6 / steps

work = {d: [] for d in devs}
poll = {d: [] for d in devs}
kernels = {d: [] for d in devs}
count = collections.Counter()
for s, e, d, n in K:
    s, e = max(s, t0), min(e, t1)
    if e <= s:
        continue
    count[d] += 1
    if names[n] == "hop_poll_kernel":
        poll[d].append((s, e))
    else:
        work[d].append((s, e))
        kernels[d].append((s, e, names[n]))
U = {d: union(work[d]) for d in devs}
both = length(intersect(U[devs[0]], U[devs[1]]))
busy = {d: length(U[d]) for d in devs}
span = t1 - t0
print(f"{sys.argv[1]}: {steps} steps, step {ms(span):.2f} ms (traced)")
print(f"kernels per step: " + ", ".join(f"dev{d} {count[d] / steps:.1f}" for d in devs))
print(f"work busy (no hop_poll): " + ", ".join(f"dev{d} {ms(busy[d]):.2f}" for d in devs))
print(f"both GPUs working      {ms(both):6.2f}")
for d in devs:
    print(f"dev{d} alone             {ms(busy[d] - both):6.2f}")
print(f"neither working        {ms(span - busy[devs[0]] - busy[devs[1]] + both):6.2f}")
print("hop_poll spin: " + ", ".join(f"dev{d} {ms(length(union(poll[d]))):.2f}" for d in devs))
other = {devs[0]: devs[1], devs[1]: devs[0]}
for d in devs:
    alone = collections.Counter()
    ou = U[other[d]]
    j = 0
    for s, e, n in sorted(kernels[d]):
        while j < len(ou) and ou[j][1] <= s:
            j += 1
        cur, k, free = s, j, 0
        while k < len(ou) and ou[k][0] < e:
            if ou[k][0] > cur:
                free += ou[k][0] - cur
            cur, k = max(cur, ou[k][1]), k + 1
        if cur < e:
            free += e - cur
        alone[family(n)] += free
    print(f"dev{d} alone, by kernel family (ms per step):")
    for f, v in alone.most_common(14):
        print(f"   {f:45s} {ms(v):6.3f}")
