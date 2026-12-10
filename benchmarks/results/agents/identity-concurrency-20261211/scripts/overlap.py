import json,sys
# overlap.py RUN.jsonl : per request, computed prompt rows and whether another client was decoding during its prefill window
recs=[json.loads(l) for l in open(sys.argv[1]) if l.strip()]
rows=[(r.get("client"),r["task"]+("@"+r["project"] if r["project"][-2:-1]=="-" else ""),i,x) for r in recs if "rows" in r for i,x in enumerate(r["rows"])]
for c,n,i,x in sorted(rows,key=lambda t:t[3]["began"]):
    t0=x["began"]; tf=t0+(x["ttft_s"] or 0)
    dec=[c2 for c2,n2,i2,z in rows if c2!=c and z["began"]+(z["ttft_s"] or 0)<tf and z["end"]>t0]
    pre=[c2 for c2,n2,i2,z in rows if c2!=c and z["began"]<tf and z["began"]+(z["ttft_s"] or 0)>t0]
    print(f"c{c} {n[:40]:40s} r{i} comp={x['prompt_tokens']-x['restored']:6d} rest={x['restored']:6d} dec_during_prefill={sorted(set(dec))} pre={sorted(set(pre))} sha={x['sha256'][:8]}")
