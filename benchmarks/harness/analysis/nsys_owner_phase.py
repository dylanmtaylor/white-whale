#!/usr/bin/env python3
"""usage: nsys_owner_phase.py <sqlite> [--top N] [--layers]
Per-kernel table for the owner-only attention/indexer phase of decode (capture taken with DS4_NVTX=1).

Every kernel is attributed to the engine-thread NVTX `attn_q` range it was launched from (one range
per layer per target pass). The owner GPU of a range is the device that runs the attention core
(`fast_*` / flash `attend`), else the device with the most kernel time in the range.

For each (kernel, role) the table gives launches per step and per range, mean / median / p90
duration, the dominant grid x block, registers and shared memory, and three critical-path terms on
the owner GPU:
  excl   time the kernel runs while no other owner kernel of the phase runs (serial chain time),
  gap    owner-idle time between the previous owner kernel's end and this kernel's start, split into
         peer-busy (waiting on the peer: TP half, wires) and both-idle (latency / host),
  ovl    the rest of the kernel's time (overlapped by another owner kernel on another stream).
The phase window of a range runs from the first owner kernel start to the last owner kernel end.
Steps are counted from `gather_embed` on one device."""
import bisect, collections, re, sqlite3, statistics, sys

args = [a for a in sys.argv[1:] if not a.startswith("--")]
TOP = 40
for i, a in enumerate(sys.argv):
    if a == "--top": TOP = int(sys.argv[i + 1]); args.remove(sys.argv[i + 1])
db = sqlite3.connect(args[0])
names = dict(db.execute("select id,value from StringIds"))
K = db.execute("""select start,end,deviceId,streamId,shortName,correlationId,gridX,gridY,gridZ,blockX,blockY,
                  registersPerThread,staticSharedMemory+dynamicSharedMemory from CUPTI_ACTIVITY_KIND_KERNEL
                  order by start""").fetchall()
rt = {}
for s, e, c, g in db.execute("select start,end,correlationId,globalTid from CUPTI_ACTIVITY_KIND_RUNTIME"):
    if c not in rt or s < rt[c][0]: rt[c] = (s, g)
main = collections.Counter(g for s, g in rt.values()).most_common(1)[0][0]
nv = db.execute("""select start,end,coalesce(text,(select value from StringIds where id=textId)),globalTid
                   from NVTX_EVENTS where end is not null and eventType=59""").fetchall()
ranges = sorted((s, e) for s, e, t, g in nv if t == "attn_q" and g == main)
starts = [r[0] for r in ranges]
devs = sorted({k[2] for k in K})
steps = max(sum(1 for k in K if names[k[4]] == "gather_embed" and k[2] == d) for d in devs)

# step boundaries (launch times of gather_embed on the first device) -> layer index of each range
ge = sorted(rt[k[5]][0] for k in K if names[k[4]] == "gather_embed" and k[2] == devs[0] and k[5] in rt)
# layer index = count of ranges since the step's gather_embed
li = []
for idx, (s, e) in enumerate(ranges):
    j = bisect.bisect_right(ge, s) - 1
    if j < 0: li.append(None); continue
    first = bisect.bisect_left(starts, ge[j])
    li.append(idx - first)

inst = collections.defaultdict(list)  # range index -> kernels
for k in K:
    c = k[5]
    if c not in rt or rt[c][1] != main: continue
    t = rt[c][0]
    j = bisect.bisect_right(starts, t) - 1
    if j >= 0 and t <= ranges[j][1]: inst[j].append(k)

def union(xs):
    out = []
    for s, e in sorted(xs):
        if out and s <= out[-1][1]: out[-1][1] = max(out[-1][1], e)
        else: out.append([s, e])
    return out
_starts = {}
def covered(u, s, e):  # time of [s,e) covered by union u
    t = 0
    key = id(u)
    if key not in _starts or _starts[key][0] is not u: _starts[key] = (u, [x[0] for x in u])
    i = bisect.bisect_right(_starts[key][1], s) - 1
    i = max(i, 0)
    while i < len(u) and u[i][0] < e:
        a, b = max(u[i][0], s), min(u[i][1], e)
        if a < b: t += b - a
        i += 1
    return t

# all kernels per device (for "peer busy" during owner gaps, whatever range launched them)
allk = {d: union([(k[0], k[1]) for k in K if k[2] == d]) for d in devs}
cp = db.execute("select start,end,deviceId from CUPTI_ACTIVITY_KIND_MEMCPY").fetchall()
allc = {d: union([(s, e) for s, e, dd in cp if dd == d]) for d in devs}
busy = {d: union(allk[d] + allc[d]) for d in devs}

S = collections.defaultdict(lambda: {"dur": [], "excl": 0, "gap_peer": 0, "gap_idle": 0, "n": 0,
                                     "shape": collections.Counter(), "regs": collections.Counter(),
                                     "smem": collections.Counter(), "layers": collections.Counter()})
phase_wall = []; owner_busy = []; owner_dev = collections.Counter(); per_layer = collections.defaultdict(list)
for j, ks in inst.items():
    if li[j] is None: continue
    core = [k for k in ks if names[k[4]].startswith("fast_") or names[k[4]] == "attend"]
    if core: own = collections.Counter(k[2] for k in core).most_common(1)[0][0]
    else:
        tt = collections.Counter()
        for k in ks: tt[k[2]] += k[1] - k[0]
        own = tt.most_common(1)[0][0]
    owner_dev[own] += 1
    ok = sorted([k for k in ks if k[2] == own])
    peer = [d for d in devs if d != own]
    w0, w1 = ok[0][0], max(k[1] for k in ok)
    phase_wall.append(w1 - w0); per_layer[li[j]].append(w1 - w0)
    owner_busy.append(sum(e - s for s, e in union([(k[0], k[1]) for k in ok])))
    prev_end = w0
    for idx, k in enumerate(ok):
        n = names[k[4]]; st = S[(n, "owner")]
        st["n"] += 1; st["dur"].append(k[1] - k[0]); st["layers"][li[j]] += 1
        st["shape"][(k[6], k[7], k[8], k[9], k[10])] += 1; st["regs"][k[11]] += 1; st["smem"][k[12]] += 1
        others = union([(o[0], o[1]) for o in ok if o is not k])
        st["excl"] += (k[1] - k[0]) - covered(others, k[0], k[1])
        if k[0] > prev_end:
            g0, g1 = prev_end, k[0]
            pb = sum(covered(busy[p], g0, g1) for p in peer)
            st["gap_peer"] += pb; st["gap_idle"] += (g1 - g0) - pb
        prev_end = max(prev_end, k[1])
    for k in ks:
        if k[2] == own: continue
        n = names[k[4]]; st = S[(n, "peer")]
        st["n"] += 1; st["dur"].append(k[1] - k[0]); st["layers"][li[j]] += 1
        st["shape"][(k[6], k[7], k[8], k[9], k[10])] += 1; st["regs"][k[11]] += 1; st["smem"][k[12]] += 1

print(f"{args[0]}")
print(f"steps {steps}; attn_q ranges {len(ranges)} ({len(ranges)/steps:.1f}/step); owner device counts {dict(owner_dev)}")
print(f"owner phase wall (first owner kernel start -> last owner kernel end): {sum(phase_wall)/1e6/steps:.2f} ms/step, "
      f"owner busy {sum(owner_busy)/1e6/steps:.2f} ms/step, mean per range {statistics.mean(phase_wall)/1e3:.1f} us")
tot_ex = sum(v["excl"] for (n, r), v in S.items() if r == "owner")
tot_gp = sum(v["gap_peer"] for (n, r), v in S.items() if r == "owner")
tot_gi = sum(v["gap_idle"] for (n, r), v in S.items() if r == "owner")
print(f"owner critical chain: exclusive kernel time {tot_ex/1e6/steps:.2f} + gaps waiting on peer {tot_gp/1e6/steps:.2f} "
      f"+ gaps both idle {tot_gi/1e6/steps:.2f} ms/step")
print()
hdr = (f"{'kernel':34} {'role':5} {'n/step':>7} {'n/rng':>6} {'mean us':>8} {'p50 us':>7} {'p90 us':>7} "
       f"{'GPU ms/st':>9} {'excl ms':>8} {'gapPeer':>8} {'gapIdle':>8}  grid x block (share)  regs smem")
print(hdr)
rows = sorted(S.items(), key=lambda x: (x[0][1] != "owner", -(x[1]["excl"] + x[1]["gap_peer"] + x[1]["gap_idle"]) if x[0][1] == "owner" else -sum(x[1]["dur"])))
for (n, r), v in rows[:TOP]:
    d = sorted(v["dur"]); m = statistics.mean(d); p50 = d[len(d) // 2]; p90 = d[int(len(d) * 0.9)]
    shp, sc = v["shape"].most_common(1)[0]
    shs = f"({shp[0]},{shp[1]},{shp[2]})x({shp[3]},{shp[4]}) {sc/v['n']:.0%}"
    print(f"{n[:34]:34} {r:5} {v['n']/steps:7.1f} {v['n']/steps/max(1,len(v['layers'])):6.2f} "
          f"{m/1e3:8.1f} {p50/1e3:7.1f} {p90/1e3:7.1f} {sum(d)/1e6/steps:9.3f} {v['excl']/1e6/steps:8.3f} "
          f"{v['gap_peer']/1e6/steps:8.3f} {v['gap_idle']/1e6/steps:8.3f}  {shs:28} {v['regs'].most_common(1)[0][0]:4} {v['smem'].most_common(1)[0][0]}")
if "--layers" in sys.argv:
    print("\nowner phase wall per layer index (us, mean over steps)")
    for l in sorted(per_layer):
        print(f"  layer {l:2}: {statistics.mean(per_layer[l])/1e3:7.1f}")
    print("\nkernels by layer index (owner, launches per step at that layer)")
    for (n, r), v in rows[:TOP]:
        if r != "owner": continue
        ls = sorted(v["layers"])
        print(f"  {n[:34]:34} layers {ls if len(ls) < 41 else str(len(ls))+' layers'}")
