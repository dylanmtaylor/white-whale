import sys,datetime,collections,statistics as st,os
sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from parse import load,phases
def local(t): return datetime.datetime.fromisoformat(t).astimezone(datetime.timezone.utc).replace(tzinfo=None)
curve=collections.defaultdict(list); c6rows=[]; ups=[]; c1=[]
used=[]
for base in sys.argv[1:]:
    if not os.path.exists(base+'.meta') or 'DS4_MOE_STATS=1' not in open(base+'.meta').read()+open(base+'.env').read(): continue
    ph=[(n,local(t)) for n,t in phases(base+'.meta')]
    def phase_of(t):
        for n,e in ph:
            if t<=e: return n
        return 'after'
    k=0
    for p in load(base+'.server.log.gz'):
        if p[1]!='verify': continue
        f=phase_of(p[0])
        if f=='coding':
            curve[p[2]].append(p[4]/40); c6rows.append(p[2]); ups.append((p[2],p[5])); k+=1
        if f=='coding-c1': c1.append((p[2],p[4]/40))
    if k: used.append((base,k))
print('runs',used)
m={r:st.mean(v) for r,v in curve.items() if len(v)>=5}
print('pooled C6-phase curve rows:distinct(n):')
print(' '.join(f'{r}:{m[r]:.1f}({len(curve[r])})' for r in sorted(m)))
big=[r for r in c6rows if r>=30]
print('C6 passes rows>=30: n=%d mean rows %.1f; share of passes with rows>=30: %.2f'%(len(big),st.mean(big),len(big)/len(c6rows)))
# rows-only inflation weighted over passes with rows>=30
def interp(r):
    ks=sorted(m)
    if r in m: return m[r]
    lo=max(k for k in ks if k<r); hi=min(k for k in ks if k>r)
    return m[lo]+(m[hi]-m[lo])*(r-lo)/(hi-lo)
tot=0;tot2=0;tot42=0;tot51=0
for r in big:
    if r not in m: continue
    a=r//2; b=r-a
    tot+=m[r]; tot2+=interp(a)+interp(b)
    tot42+=interp(round(r*4/6))+interp(r-round(r*4/6)); tot51+=interp(round(r*5/6))+interp(r-round(r*5/6))
print('rows-only proxy, weighted over rows>=30 passes: 3+3 %+.1f%%  4+2 %+.1f%%  5+1 %+.1f%%'%((tot2/tot-1)*100,(tot42/tot-1)*100,(tot51/tot-1)*100))
for R in [36,40,42,48]:
    print(f' R={R}: D={interp(R):.1f} D(R/2)={interp(R//2):.1f} 3+3 {2*interp(R//2)/interp(R)*100-100:+.1f}%')
print('uploads/pass rows>=30: %.2f'%st.mean(u for r,u in ups if r>=30))
if c1: print('C1 phase passes %d mean rows %.2f mean distinct %.2f'%(len(c1),st.mean(r for r,_ in c1),st.mean(d for _,d in c1)))
