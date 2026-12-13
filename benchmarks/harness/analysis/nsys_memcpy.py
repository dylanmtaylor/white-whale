#!/usr/bin/env python3
"""usage: nsys_memcpy.py <sqlite> [<sqlite> ...]
PCIe view of an nsys export (docs/notes/pcie-nvme-bandwidth-audit-2026-12-13.md):
  - every memcpy grouped by device, kind (HtoD / DtoH / PtoP / DtoD), source and destination memory
    (pageable / pinned / device), size class and issuing API: count, bytes, busy ms, GB/s while copying,
    average size and duration; per decode step when the step kernel (gather_embed) is present
  - large uploads (> 8 MB, the expert slots): per-device link occupancy (union of copy intervals),
    concurrency on one device and across both, burst sizes, streams
  - memsets per device
GB/s is bytes / copy duration, i.e. the link rate while the copy runs, not an average over the window."""
import collections
import sqlite3
import sys

KIND = {1: "HtoD", 2: "DtoH", 8: "DtoD", 9: "HtoH", 10: "PtoP"}
MEM = {0: "pageable", 1: "pinned", 2: "device", 4: "managed", 7: "unknown"}
SIZES = [(256, "<=256B"), (4096, "<=4KiB"), (65536, "<=64KiB"), (1 << 20, "<=1MiB"), (8 << 20, "<=8MiB"),
         (32 << 20, "<=32MiB")]


def size_class(b):
    return next((n for lim, n in SIZES if b <= lim), ">32MiB")


def union(iv):
    total, cur = 0, None
    for s, e in sorted(iv):
        if cur is None or s > cur[1]:
            if cur:
                total += cur[1] - cur[0]
            cur = [s, e]
        else:
            cur[1] = max(cur[1], e)
    return total + (cur[1] - cur[0] if cur else 0)


def concurrency(iv):
    events = sorted([(s, 1) for s, _ in iv] + [(e, -1) for _, e in iv])
    hist, level, last = collections.Counter(), 0, None
    for t, d in events:
        if last is not None and level:
            hist[level] += t - last
        level += d
        last = t
    return hist


def main(path):
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    names = dict(db.execute("select id,value from StringIds"))
    t0, t1 = db.execute("select min(start),max(end) from CUPTI_ACTIVITY_KIND_KERNEL").fetchone()
    embed = [k for k, v in names.items() if v == "gather_embed"]
    passes = db.execute(f"select count(*) from CUPTI_ACTIVITY_KIND_KERNEL where shortName in ({','.join(map(str, embed)) or -1})").fetchone()[0]
    ndev = db.execute("select count(distinct deviceId) from CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0] or 1
    steps = passes / ndev
    api = dict(db.execute("select correlationId,nameId from CUPTI_ACTIVITY_KIND_RUNTIME"))
    print(f"=== {path}: window {(t1 - t0) / 1e9:.3f} s, {steps:.0f} steps (gather_embed per device)")
    groups = collections.defaultdict(lambda: [0, 0, 0])
    big = collections.defaultdict(list)
    streams = collections.defaultdict(collections.Counter)
    for dev, st, s, e, b, kind, sk, dk, corr in db.execute(
            "select deviceId,streamId,start,end,bytes,copyKind,srcKind,dstKind,correlationId from CUPTI_ACTIVITY_KIND_MEMCPY"):
        call = names.get(api.get(corr), "?").split("_v")[0]
        g = groups[(dev, KIND.get(kind, kind), MEM.get(sk, sk), MEM.get(dk, dk), size_class(b), call)]
        g[0] += 1; g[1] += b; g[2] += e - s
        if b > 8_000_000 and kind in (1, 10) and sk in (0, 1):
            big[dev].append((s, e)); streams[dev][st] += 1
    print(f"{'dev':>3} {'kind':5} {'src':8} {'dst':8} {'size':8} {'api':22} {'n':>7} {'n/step':>7} {'MB':>9} {'busy ms':>8} "
          f"{'ms/step':>8} {'GB/s':>6} {'avg B':>9} {'avg us':>7}")
    for key in sorted(groups):
        n, b, d = groups[key]
        per = f"{n / steps:7.2f}" if steps else "      -"
        msper = f"{d / 1e6 / steps:8.3f}" if steps else "       -"
        print(f"{key[0]:>3} {key[1]:5} {key[2]:8} {key[3]:8} {key[4]:8} {key[5]:22} {n:>7} {per} {b / 1e6:>9.2f} "
              f"{d / 1e6:>8.2f} {msper} {b / d if d else 0:>6.2f} {b / n:>9.0f} {d / n / 1e3:>7.2f}")
    allv = []
    for dev in sorted(big):
        iv = big[dev]; allv += iv
        u = union(iv)
        hist = concurrency(iv)
        print(f"uploads > 8 MB dev{dev}: {len(iv)} ({len(iv) / steps if steps else 0:.2f}/step), link busy {u / 1e6:.1f} ms = "
              f"{u / (t1 - t0):.1%} of the window; same-device concurrency (ms at level) "
              f"{ {k: round(v / 1e6, 1) for k, v in sorted(hist.items())} }; streams {dict(streams[dev])}")
    if len(big) > 1:
        hist = concurrency(allv)
        print(f"uploads > 8 MB both devices: ms at concurrency level {({k: round(v / 1e6, 1) for k, v in sorted(hist.items())})}")
    for dev, n, b, d in db.execute("select deviceId,count(*),sum(bytes),sum(end-start) from CUPTI_ACTIVITY_KIND_MEMSET group by deviceId"):
        print(f"memset dev{dev}: {n} ({n / steps if steps else 0:.1f}/step), {b / 1e6:.1f} MB, {d / 1e6:.2f} ms")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for p in sys.argv[1:]:
        main(p)
