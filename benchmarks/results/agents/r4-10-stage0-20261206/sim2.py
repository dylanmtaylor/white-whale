import sys; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from sim import sim, single
S=5.2; R=37
def grp(Sg, Dshare, tp=True):
    Rg=R*Sg/S
    return dict(h_attn=143+31.7*Sg, h_ffn=68+7*Sg/S, h_acq=14+67*(Sg-1)/(S-1)+76*Sg/S, h_launch=44+6*(Sg-1)/(S-1), h_fin=7,
        g_attn=(3330+433*Rg)/40, g_tp=19.5+18*(Rg-8)/29+2.6, g_tpfull=0 if tp else 38+3*(Rg-8)/29, g_router=16,
        g_exp=480*Dshare+12+22*(Rg-8)/29+10, fetch=186*Sg/S, g_fin=35+5*Rg/37)
def single_tp_off():
    d=single(); d['g_tpfull']=82; return d
base_on=sim([single()],tp=True)[0]; base_off=sim([single_tp_off()],tp=False)[0]
print(f'single batch: TP on {base_on:.0f}, TP off {base_off:.0f} us/layer')
# D shares from the rows-only proxy and the session model (S1 histogram)
cases={'3+3':[(S/2,None),(S/2,None)],'4+2':[(S*4/6,None),(S*2/6,None)],'5+1':[(S*5/6,None),(S/6,None)]}
infl={'3+3':(0.315,0.298),'4+2':(0.245,0.270),'5+1':(0.147,0.182)}
# split the union share in proportion to each group's model distinct count (S1 model: 27.1,46.6,62.1,75.0,86.1,95.8)
Dm={1:27.1,2:46.6,3:62.1,4:75.0,5:86.1,6:95.8}
parts={'3+3':(3,3),'4+2':(4,2),'5+1':(5,1)}
for name,(a,b) in parts.items():
    for tp in (True,False):
        for src,inf in zip(('rows proxy','session model'),infl[name]):
            tot=1+inf; sa=tot*Dm[a]/(Dm[a]+Dm[b]); sb=tot-sa
            gs=[grp(S*a/6,sa,tp),grp(S*b/6,sb,tp)]
            cyc,hb=sim(gs,tp=tp)
            base=base_on if tp else base_off
            print(f'{name} TP {"on " if tp else "off"} ({src} infl {inf*100:+.1f}%): {cyc:.0f} us/layer, {100*(cyc/base-1):+.1f}% vs single, {(cyc-base)*40/1000*1752/1854:+.1f} ms/pass (calibrated); host busy {hb:.0f}')
