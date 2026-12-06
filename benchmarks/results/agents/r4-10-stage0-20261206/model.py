import json,sys
d=json.load(open(sys.argv[1]))
dec=d['decode']
K=6
Q=[]
for row in dec:
    s=sum(row); Q.append([min(1.0,K*c/s) for c in row])
def Dl(q,n,s): return sum(1-(1-(1-(1-x)**n))**s for x in q)
def D(n,s): return [Dl(q,n,s) for q in Q]
mean=lambda v: sum(v)/len(v)
target=float(sys.argv[2])
lo,hi=0.1,8.0
for _ in range(50):
    m=(lo+hi)/2
    if mean(D(m,1))<target: lo=m
    else: hi=m
n=lo
print(f'n_eff={n:.3f}')
Ds={s:D(n,s) for s in range(1,7)}
for s in range(1,7): print(f' sessions={s}: model distinct/layer {mean(Ds[s]):.1f}')
S6=sum(Ds[6])
print('3+3 %+.1f%%  4+2 %+.1f%%  5+1 %+.1f%%'%((2*sum(Ds[3])/S6-1)*100,((sum(Ds[4])+sum(Ds[2]))/S6-1)*100,((sum(Ds[5])+sum(Ds[1]))/S6-1)*100))
inf=sorted(2*a/b-1 for a,b in zip(Ds[3],Ds[6]))
print('per-layer 3+3: min %.1f median %.1f max %.1f'%(inf[0]*100,inf[len(inf)//2]*100,inf[-1]*100))
# independent-token (rows-only) curve
for R in [8,16,24,36,48]:
    print(f'  iid tokens R={R}: {mean(D(R,1)):.1f}')
