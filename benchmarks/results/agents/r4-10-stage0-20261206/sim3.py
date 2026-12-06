import sys; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from sim import sim, single
from sim2 import grp, single_tp_off
HK=('h_attn','h_ffn','h_acq','h_launch','h_fin')
def scale(d,f): d=dict(d); [d.__setitem__(k,d[k]*f) for k in HK]; return d
def nofetch(d): d=dict(d); d['fetch']=0; return d
S=5.2
for tp in (True,False):
    b=single() if tp else single_tp_off()
    a=grp(S/2,1.315/2,tp)
    for f in (1.0,0.75,0.5,0.25,0.0):
        s1=sim([scale(b,f)],tp=tp)[0]; s2,hb=sim([scale(a,f)]*2,tp=tp)
        print(f'TP {"on " if tp else "off"} host x{f:.2f}: single {s1:.0f}  3+3 {s2:.0f}  ({100*(s2/s1-1):+.1f}%)  split host busy {hb:.0f}')
    # host x1.5 stress (untraced is lower, but check headroom)
    s1=sim([scale(b,1.5)],tp=tp)[0]; s2,hb=sim([scale(a,1.5)]*2,tp=tp)
    print(f'TP {"on " if tp else "off"} host x1.50: single {s1:.0f}  3+3 {s2:.0f}  ({100*(s2/s1-1):+.1f}%)  split host busy {hb:.0f}')
    s1=sim([nofetch(b)],tp=tp)[0]; s2,_=sim([nofetch(a)]*2,tp=tp)
    print(f'TP {"on " if tp else "off"} no fetches (R4-7 ideal): single {s1:.0f}  3+3 {s2:.0f} ({100*(s2/s1-1):+.1f}%)')
# break-even inflation, TP on/off, today host
for tp in (True,False):
    b=single() if tp else single_tp_off(); s1=sim([b],tp=tp)[0]
    for inf in [x/100 for x in range(0,121,5)]:
        s2=sim([grp(S/2,(1+inf)/2,tp)]*2,tp=tp)[0]
        if s2>=s1: print(f'TP {"on" if tp else "off"}: break-even inflation ~{inf*100:.0f}%'); break
