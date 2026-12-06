import sys; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from sim import sim, single
from sim2 import grp, single_tp_off
Dm={1:27.1,2:46.6,3:62.1,4:75.0,5:86.1,6:95.8}
for n,splits in ((6,[(3,3),(4,2),(2,4),(5,1),(1,5)]),(5,[(3,2),(2,3),(4,1),(1,4)]),(4,[(2,2),(3,1),(1,3)])):
    S=5.2*n/6  # scale rows/sessions to n
    for tp in (True,False):
        b=single() if tp else single_tp_off()
        # scale single batch to n sessions roughly: attention/experts by sessions share
        from sim2 import grp as g2
        base=sim([g2(5.2*n/6, Dm[n]/Dm[6], tp)],tp=tp)[0]
        for a,c in splits:
            sa=Dm[a]/Dm[6]; sc=Dm[c]/Dm[6]
            cyc,hb=sim([g2(5.2*a/6,sa,tp),g2(5.2*c/6,sc,tp)],tp=tp)
            inf=(Dm[a]+Dm[c])/Dm[n]-1
            print(f'n={n} {a}+{c} TP {"on " if tp else "off"}: infl {inf*100:+.1f}%  single {base:.0f}  split {cyc:.0f} ({100*(cyc/base-1):+.1f}%) host {hb:.0f}')
