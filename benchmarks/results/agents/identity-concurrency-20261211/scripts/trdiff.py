import json,sys,os
# trdiff.py DIR_A DIR_B : per transcript, first diverging assistant message and char offset
A,B=sys.argv[1],sys.argv[2]
for f in sorted(os.listdir(A)):
    pb=os.path.join(B,f)
    if not os.path.exists(pb): continue
    ma=json.load(open(os.path.join(A,f)))["messages"]; mb=json.load(open(pb))["messages"]
    ai=[m for m in ma if m["role"]=="assistant"]; bi=[m for m in mb if m["role"]=="assistant"]
    res="identical" if ma==mb else None
    if res is None:
        for i,(x,y) in enumerate(zip(ai,bi)):
            if x!=y:
                for k in ("reasoning_content","content","tool_calls"):
                    sx=json.dumps(x.get(k)); sy=json.dumps(y.get(k))
                    if sx!=sy:
                        n=next((j for j,(c,d) in enumerate(zip(sx,sy)) if c!=d),min(len(sx),len(sy)))
                        res=f"assistant msg {i} field {k} char {n} of {len(sx)}/{len(sy)}: ...{sx[max(0,n-40):n+30]!r} | {sy[max(0,n-40):n+30]!r}"
                        break
                break
        if res is None: res=f"assistant msgs {len(ai)}/{len(bi)} equal prefix; other diff"
    print(f, res)
