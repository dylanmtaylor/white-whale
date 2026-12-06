import sys, runpy, io, contextlib, statistics, collections
path=sys.argv[1]; sys.argv=['x',path]
with contextlib.redirect_stdout(io.StringIO()):
    g=runpy.run_path('benchmarks/harness/analysis/nsys_owner_phase.py')
inst,li,names,steps,rt,busy=g['inst'],g['li'],g['names'],g['steps'],g['rt'],g['busy']
db=g['db']
rtend={c:e for s,e,c in db.execute("select start,end,correlationId from CUPTI_ACTIVITY_KIND_RUNTIME")}
gaps=[];lead=[];streams=collections.Counter(); late=0; n=0; prs=collections.Counter()
for j,ks in inst.items():
    if li[j] is None: continue
    core=[k for k in ks if names[k[4]].startswith('fast_')]
    own=core[0][2] if core else ks[0][2]
    ok=sorted(k for k in ks if k[2]==own)
    streams[len({k[3] for k in ok})]+=1
    for a,b in zip(ok,ok[1:]):
        gp=b[0]-max(a[1],0)
        if gp>0:
            peer=[d for d in busy if d!=own][0]
            gaps.append((gp, g['covered'](busy[peer],a[1],b[0])>0))
    for k in ok:
        n+=1
        q=k[0]-rtend.get(k[5],k[0])   # start - launch API end: >0 queued on GPU behind work
        lead.append(q)
        if q<2000: late+=1   # started within 2us of launch: GPU was waiting for the host
gi=sorted(x for x,p in gaps if not p); gp=sorted(x for x,p in gaps if p)
pct=lambda v,q: v[int(len(v)*q)]/1e3 if v else 0
print(path.split('/')[-1])
print(f" owner streams per range: {dict(streams)}")
print(f" owner inter-kernel gaps with peer idle too: n/step {len(gi)/steps:.0f}  p50 {pct(gi,.5):.2f} us p90 {pct(gi,.9):.2f} us  sum {sum(gi)/1e6/steps:.2f} ms/step")
print(f" owner gaps while peer busy: n/step {len(gp)/steps:.0f}  p50 {pct(gp,.5):.2f} us p90 {pct(gp,.9):.2f} us  sum {sum(gp)/1e6/steps:.2f} ms/step")
lead.sort()
print(f" launch-to-start (queue depth) owner kernels: p10 {pct(lead,.1):.1f} us p50 {pct(lead,.5):.1f} us p90 {pct(lead,.9):.1f} us; started <2us after launch API end: {late/n:.1%}")
