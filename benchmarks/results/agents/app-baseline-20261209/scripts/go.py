import json
def rates(p):
    g=p['steps_gated']; t1=p['gated_top1_hit']; t2=p['gated_top2_hit']; t4=p['gated_top4_hit']
    solo=g+p['steps_drafted']+p['steps_other']
    gt=p['gated_time_ms']-p['probe_ms']; tot=gt+p['drafted_time_ms']+p['other_time_ms']
    return dict(g=g,solo=solo,p=t1/g,q=t2/(g-t1),top4=t4/g,share=g/solo,f=gt/tot,S=gt/g)
def G(f,g): return 1/((1-f)+f/(1+g))-1
def model(r,row):
    h=r['p']+(1-r['p'])*r['q']; g=(1+h)*r['S']/(r['S']+2*row)-1
    s=1/(2-h)
    return h,g,G(r['f'],g),G(r['f']*s,g)
def needq(p,f,S,row,target=0.15):
    # q needed for G>=target (parity-free) ; None if impossible
    for q1000 in range(0,1001):
        q=q1000/1000; h=p+(1-p)*q; g=(1+h)*S/(S+2*row)-1
        if G(f,g)>=target: return q
    return None
import os; src=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'app') + '/'
print("| run | task | solo steps | gated | gated share (steps) | gated share (time) | p | q | top4 | S gated ms | h | g@0.75 | G free@0.75 | G parity@0.75 | g@1.5 | G free@1.5 | G parity@1.5 |")
print("|"+"---|"*17)
for f in ['c1-1','effort-low','effort-max']:
    rs=[json.loads(l) for l in open(src+f+'.jsonl')]
    for r in rs:
        if r.get('log'): continue
        name='**all**' if r.get('summary') else r['task']
        x=rates(r['probe']); h,g1,G1,P1=model(x,0.75); _,g2,G2,P2=model(x,1.5)
        print(f"| {f} | {name} | {x['solo']} | {x['g']} | {x['share']*100:.2f} % | {x['f']*100:.2f} % | {x['p']:.3f} | {x['q']:.3f} | {x['top4']:.3f} | {x['S']:.2f} | {h:.3f} | {g1*100:+.1f} % | {G1*100:+.2f} % | {P1*100:+.2f} % | {g2*100:+.1f} % | {G2*100:+.2f} % | {P2*100:+.2f} % |")
rs=[json.loads(l) for l in open(src+'c1-1.jsonl')]; x=rates(rs[-1]['probe'])
# f needed for +15% even with q=1 (h=1): g max
for row in (0.75,1.5):
    g=(2)*x['S']/(x['S']+2*row)-1
    # solve G(f,g)=0.15 -> f = (1-1/1.15)/(1-1/(1+g))
    fneed=(1-1/1.15)/(1-1/(1+g))
    print(f"row {row}: best-case g (h=1) = {g*100:.1f} %, f needed for +15 % = {fneed*100:.1f} %; parity-limited f needed = {fneed*2*100:.1f} % of time (s=1/(2-1)=1)")
# Parity-limited model as in the tree note §3.1 (used in the report): phi = 1/(2-h), g = (1+phi h) S / (S + phi (2r + F)) - 1
def par(r,row,F=0.0):
    h=r['p']+(1-r['p'])*r['q']; phi=1/(2-h)
    g=(1+phi*h)*r['S']/(r['S']+phi*(2*row+F))-1
    return G(r['f'],g)
for f in ['c1-1','effort-low','effort-max']:
    for rr in [json.loads(l) for l in open(src+f+'.jsonl')]:
        if rr.get('log'): continue
        x=rates(rr['probe']); name='all' if rr.get('summary') else rr['task']
        print('parity §3.1', f, name, " ".join(f"r{row}/F{F}:{par(x,row,F)*100:+.2f}%" for row in (0.75,1.5) for F in (0,0.65)))
