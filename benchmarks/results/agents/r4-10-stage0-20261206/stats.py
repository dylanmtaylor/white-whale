import sys,datetime,collections,statistics as st
sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from parse import load,phases
def local(t): return datetime.datetime.fromisoformat(t).astimezone(datetime.timezone.utc).replace(tzinfo=None)
for base in sys.argv[1:]:
    ph=[(n,local(t)) for n,t in phases(base+'.meta')]
    passes=load(base+'.server.log.gz')
    def phase_of(t):
        for n,e in ph:
            if t<=e: return n
        return 'after'
    by=collections.defaultdict(list)
    for p in passes:
        if p[1]=='verify': by[phase_of(p[0])].append(p)
    print('==',base)
    for n,lst in by.items():
        rows=[p[2] for p in lst]; u=[p[4]/40 for p in lst]; up=[p[5] for p in lst]
        print(f' {n:10s} passes={len(lst)} rows mean={st.mean(rows):.1f} med={st.median(rows)} distinct/layer mean={st.mean(u):.1f} uploads/pass={st.mean(up):.2f}')
        h=collections.defaultdict(list)
        for p in lst: h[p[2]].append(p[4]/40)
        print('   rows:distinct(n) ', ' '.join(f'{r}:{st.mean(v):.1f}({len(v)})' for r,v in sorted(h.items()) if len(v)>=3))
