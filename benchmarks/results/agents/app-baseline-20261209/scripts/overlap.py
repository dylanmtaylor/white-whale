#!/usr/bin/env python3
"""Per-request decode rate by concurrency and prefill overlap (multi-session-50k note, 2026-12-10).
Usage (from app/): python3 ../scripts/overlap.py c1-1.jsonl c2.jsonl c3.jsonl"""
import json, sys
def load(fn):
    reqs=[]
    for l in open(fn):
        r=json.loads(l)
        if 'task' not in r: continue
        for row in r['rows']:
            if row.get('began') is None or row.get('ttft_s') is None: continue
            reqs.append(dict(client=r.get('client',0), b=row['began'], f=row['began']+row['ttft_s'], e=row['end'], out=row['output_tokens'], pt=row['prompt_tokens']))
    return reqs
DT=0.01
for fn in sys.argv[1:]:
    reqs=load(fn); ncl=1+max(r['client'] for r in reqs)
    t0=min(r['b'] for r in reqs); n=int((max(r['e'] for r in reqs)-t0)/DT)+1
    dec=[[0]*n for _ in range(ncl)]; pre=[[0]*n for _ in range(ncl)]
    for r in reqs:
        for i in range(int((r['b']-t0)/DT), int((r['f']-t0)/DT)): pre[r['client']][i]=1
        for i in range(int((r['f']-t0)/DT), int((r['e']-t0)/DT)): dec[r['client']][i]=1
    print(fn, 'requests', len(reqs))
    for c in range(ncl):
        oth=[k for k in range(ncl) if k!=c]
        tot=sum(dec[c]); h=[0]*ncl; po=0
        for i in range(n):
            if dec[c][i]:
                h[sum(dec[k][i] for k in oth)]+=1
                po+= any(pre[k][i] for k in oth)
        print(f"  client {c}: decode {tot*DT:.1f}s; time share with 0/1/2 other decoders {[round(x/tot,3) for x in h]}; others prefilling {po/tot:.3f}")
    # bin requests by mean number of other decoders
    bins={}
    for r in reqs:
        a=int((r['f']-t0)/DT); b=int((r['e']-t0)/DT)
        if b-a<300: continue
        c=r['client']; oth=[k for k in range(ncl) if k!=c]
        od=sum(sum(dec[k][a:b]) for k in oth)/(b-a)
        op=sum(1 for i in range(a,b) if any(pre[k][i] for k in oth))/(b-a)
        key=round(od*2)/2
        s=bins.setdefault(key,[0,0.0,0.0,0])
        s[0]+=r['out']; s[1]+=(r['e']-r['f']); s[2]+=op*(r['e']-r['f']); s[3]+=1
    for k in sorted(bins):
        s=bins[k]; print(f"   mean other decoders ~{k}: n={s[3]} tok/s={s[0]/s[1]:.1f} decode_s={s[1]:.0f} prefill-overlap share={s[2]/s[1]:.3f}")
