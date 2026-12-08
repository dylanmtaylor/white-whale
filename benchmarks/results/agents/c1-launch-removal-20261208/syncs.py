import sqlite3,collections,bisect,re,sys
db=sqlite3.connect(f"file:{sys.argv[1]}?mode=ro",uri=True)
names=dict(db.execute("select id,value from StringIds"))
api={}
for s,e,n,c,g in db.execute("select start,end,nameId,correlationId,globalTid from CUPTI_ACTIVITY_KIND_RUNTIME"):
    if c not in api or e-s>api[c][1]-api[c][0]: api[c]=(s,e,re.sub(r"_v\d+$","",names[n]),g)
M={c:(k,b,d,s,e) for c,k,b,d,s,e in db.execute("select correlationId,copyKind,bytes,deviceId,start,end from CUPTI_ACTIVITY_KIND_MEMCPY")}
nv=sorted((s,e,t) for s,e,t in db.execute("select start,end,coalesce(text,(select value from StringIds where id=textId)) from NVTX_EVENTS where end is not null and eventType=59"))
att=[s for s,e,t in nv if t=="attention"]
ge=sorted(api[c][0] for c,sn,d in db.execute("select correlationId,shortName,deviceId from CUPTI_ACTIVITY_KIND_KERNEL") if names[sn]=="gather_embed" and d==0 and c in api)
def layer(t):
    j=bisect.bisect_right(ge,t)-1
    if j<0: return None
    return bisect.bisect_right(att,t)-bisect.bisect_left(att,ge[j])-1
steps=len(ge)-1
agg=collections.defaultdict(lambda:[0,0.0,0])
for c,(s,e,n,g) in api.items():
    if n in ("cudaMemcpy","cudaStreamSynchronize") and ge[0]<=s<ge[-1]:
        L=layer(s); k=M.get(c,(None,0,None,0,0))
        key=(L if L is not None and L<40 else 'tail', n, k[0], k[1])
        agg[key][0]+=1; agg[key][1]+=(e-s)/1e3; agg[key][2]+=k[1]
for k,v in sorted(agg.items(), key=lambda x:-x[1][1])[:25]:
    print(k, f"{v[0]/steps:.2f}/step", f"{v[1]/steps:.1f} us/step", f"{v[1]/v[0]:.1f} us each")
