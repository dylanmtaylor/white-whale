import json,sys,hashlib,pathlib
d=pathlib.Path(sys.argv[1])
s=json.load(open(d/"session.json"))
out={}
pr=s.get("prime_result") or {}
for k,v in (pr.items() if isinstance(pr,dict) else []):
    if isinstance(v,dict) and "hashes" in v: out["prime."+k]=hashlib.sha256(json.dumps(v["hashes"],sort_keys=True).encode()).hexdigest()[:12]
for l in open(d/"arms.jsonl"):
    a=json.loads(l)
    for p,v in a["phases"].items():
        h=v.get("hashes") or {}
        out[f'{a["name"]}.{p}']=f'ok={h.get("ok")} {h.get("good")}/{h.get("total")} digest=' + hashlib.sha256(json.dumps(h.get("rows"),sort_keys=True).encode()).hexdigest()[:12]
for k,v in out.items(): print(k,v)
