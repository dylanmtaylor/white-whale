import json,sys
# cmp.py A.jsonl B.jsonl : per job, first differing request (row sha), with B's overlap context
def load(p):
    recs=[json.loads(l) for l in open(p) if l.strip()]
    jobs={}; s=None
    for r in recs:
        if r.get("summary"): s=r
        elif "rows" in r:
            name=r["task"] if r["project"]==r["project"].rstrip("-0123456789") else r["task"]+"@"+r["project"]
            jobs[name]=r
    return jobs,s
A,sa=load(sys.argv[1]); B,sb=load(sys.argv[2])
print("session", sa["sha256"][:12], sb["sha256"][:12])
allrows=[(n,r.get("client"),x) for n,r in B.items() for x in r["rows"]]
for n in sorted(A, key=lambda k:(A[k].get("client") or 0, k)):
    if n not in B: print(" ",n,"missing in B"); continue
    ra,rb=A[n]["rows"],B[n]["rows"]
    same=A[n]["sha256"]==B[n]["sha256"]
    msg=f"  c{A[n].get('client')}/{B[n].get('client')} {n:45s} {A[n]['sha256'][:12]} {B[n]['sha256'][:12]} {'SAME' if same else 'DIFF'}"
    if not same:
        for i,(x,y) in enumerate(zip(ra,rb)):
            if x["sha256"]!=y["sha256"]:
                t0=y["began"]; tf=t0+(y["ttft_s"] or 0); t1=y["end"]
                ov=[]
                for m,c,z in allrows:
                    if m==n: continue
                    zf=z["began"]+(z["ttft_s"] or 0)
                    pre= z["began"]<t1 and zf>t0   # other prefilling during this request
                    dec= zf<t1 and z["end"]>t0
                    if pre: ov.append(f"pre:c{c}({z['prompt_tokens']-z['restored']}t,{z['began']-t0:+.1f}s)")
                    elif dec: ov.append(f"dec:c{c}")
                msg+=f"\n      first diff req {i} turn {y['turn']}: prompt {x['prompt_tokens']}/{y['prompt_tokens']} restored {x['restored']}/{y['restored']} out {x['output_tokens']}/{y['output_tokens']} ttft {x['ttft_s']}/{y['ttft_s']}\n      B overlap: {' '.join(sorted(set(ov)))}"
                break
    print(msg)
