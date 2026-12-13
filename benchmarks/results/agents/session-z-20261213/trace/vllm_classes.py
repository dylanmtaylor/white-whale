#!/usr/bin/env python3
"""vllm_classes.py <sqlite> [MIN_GRAPH_KERNELS=200]: session Z supplement to nsys_vllm_step.py.
Per device and step (target replay start to next): GPU ms and wall span of kernels in the target replay, in other graph
replays (by graph size = DSpark drafter etc.), and eager kernels; plus the position of every idle gap >= 50 us inside
the step (offset from step start, preceding/next kernel, class) and the kernel names of the non-target graphs."""
import collections, sqlite3, sys
P = sys.argv[1]
OPT = dict(a.split("=", 1) for a in sys.argv[2:] if "=" in a)
MIN = int(OPT.get("MIN_GRAPH_KERNELS", 200))
db = sqlite3.connect(f"file:{P}?mode=ro", uri=True)
names = dict(db.execute("select id,value from StringIds"))
K = db.execute("select start,end,deviceId,correlationId,shortName from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
G = {r[0]: names.get(r[1], "") for r in db.execute(
    "select correlationId,nameId from CUPTI_ACTIVITY_KIND_RUNTIME")}
per = collections.defaultdict(collections.Counter)
for s, e, d, c, n in K:
    per[(d, c)][0] += 1
for dev in sorted({k[2] for k in K}):
    ks = [k for k in K if k[2] == dev]
    def cls(k):
        api = G.get(k[3], "")
        if "GraphLaunch" in api:
            return "target" if per[(dev, k[3])][0] >= MIN else f"graph{per[(dev, k[3])][0]}"
        return "eager"
    starts = []
    seen = set()
    for i, k in enumerate(ks):
        if cls(k) == "target" and k[3] not in seen:
            seen.add(k[3]); starts.append(i)
    steps = list(zip(starts[2:-3], starts[3:-2]))
    tot = collections.Counter(); span = collections.Counter(); gaps = collections.Counter(); gpos = collections.defaultdict(list)
    gnames = collections.Counter()
    wall = 0
    for a, b in steps:
        t0 = ks[a][0]; wall += ks[b][0] - t0
        first = {}; last = {}
        prev_end = t0
        for i in range(a, b):
            s, e, _, c, n = ks[i]
            cl = cls(ks[i])
            tot[cl] += e - s
            first.setdefault((cl, c), s); last[(cl, c)] = e
            if cl.startswith("graph") or cl == "eager":
                gnames[(cl, names.get(n, n))] += 1
            if s - prev_end >= 50_000:
                key = (names.get(ks[i-1][4], "?")[:28], names.get(n, "?")[:28], cls(ks[i-1]), cl)
                gaps[key] += s - prev_end; gpos[key].append((prev_end - t0) / 1e6)
            prev_end = max(prev_end, e)
        for (cl, c), s in first.items():
            span[cl] += last[(cl, c)] - s
    n = len(steps)
    print(f"== device {dev}: {n} steps, mean interval {wall/n/1e6:.3f} ms")
    for cl in sorted(tot, key=lambda x: -tot[x]):
        print(f"   {cl:12s} kernel ms/step {tot[cl]/n/1e6:7.3f}   replay span ms/step {span[cl]/n/1e6:7.3f}")
    print("   idle gaps >= 50 us: (prev -> next) ms/step, count/step, mean offset into step")
    for key, v in gaps.most_common(8):
        p = gpos[key]
        print(f"      {key[0]:28s} -> {key[1]:28s} [{key[2]}->{key[3]}] {v/n/1e6:6.3f} {len(p)/n:5.2f}/step at {sum(p)/len(p):6.2f} ms")
    print("   non-target kernels per step (top 25):")
    for (cl, nm), c in gnames.most_common(25):
        print(f"      {cl:10s} {nm[:60]:60s} {c/n:6.2f}")
