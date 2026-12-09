#!/usr/bin/env python3
"""usage: nsys_phase_shapes.py <sqlite> [kernel,kernel,...]

Kernel launches of a light nsys decode capture (WW_NVTX=1, `nsys export --type sqlite`) grouped by
(device, innermost NVTX range open on the launching thread at the launch call, kernel, grid, block):
launches per step, mean µs per launch and ms per step (steps = device-0 `gather_embed` count).
Standard library only; opens the export read-only. Used by docs/notes/kernel-roofline-r73-2026-12-07.md
to map launch shapes to matrices (grid.x = rows / 64, grid.z = split-K for `mx_project`; grid.y =
padded job bound for the expert `project`). Never write its output into the repository.
"""
import bisect, collections, sqlite3, sys

f=sys.argv[1]; names=set(sys.argv[2].split(',')) if len(sys.argv)>2 and sys.argv[2] else None
c=sqlite3.connect(f"file:{f}?mode=ro",uri=True)
rng=collections.defaultdict(list)
for s,e,t,tid in c.execute("select start,end,text,globalTid from NVTX_EVENTS where text is not null and end is not null"):
    rng[tid].append((s,e,t))
for tid in rng: rng[tid].sort()
api={}
for cid,s,tid in c.execute("select correlationId,start,globalTid from CUPTI_ACTIVITY_KIND_RUNTIME"):
    api[cid]=(s,tid)
rows=c.execute("select s.value,k.deviceId,k.end-k.start,k.gridX,k.gridY,k.gridZ,k.blockX,k.correlationId from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName").fetchall()
steps=collections.Counter(r[1] for r in rows if r[0]=='gather_embed'); S=max(steps.values())
def phase(cid):
    a=api.get(cid)
    if not a: return '?'
    t,tid=a; L=rng.get(tid,[])
    best=None
    # innermost: latest start <= t with end >= t
    i=bisect.bisect_right(L,(t,1<<62,''))
    j=i-1; n=0
    while j>=0 and n<400:
        s,e,txt=L[j]
        if s<=t<=e: best=txt; break
        j-=1; n+=1
    return best or 'none'
agg=collections.defaultdict(list)
for n,d,t,gx,gy,gz,bx,cid in rows:
    if names and n not in names: continue
    agg[(n,d,phase(cid),(gx,gy,gz,bx))].append(t)
out=sorted(agg.items(),key=lambda kv:-sum(kv[1]))
for (n,d,ph,g),v in out:
    ms=sum(v)/S/1e6
    if ms<0.01: continue
    print(f"{ms:7.3f} ms dev{d} {ph:12s} {n:28s} g{g[0]}x{g[1]}x{g[2]} b{g[3]} {len(v)/S:6.2f}/step {sum(v)/len(v)/1e3:8.2f} us")
