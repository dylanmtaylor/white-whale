import sqlite3,collections,bisect,re,sys
db=sqlite3.connect(f"file:{sys.argv[1]}?mode=ro",uri=True)
names=dict(db.execute("select id,value from StringIds"))
api={}
for s,e,n,c,g in db.execute("select start,end,nameId,correlationId,globalTid from CUPTI_ACTIVITY_KIND_RUNTIME"):
    if c not in api or e-s>api[c][1]-api[c][0]: api[c]=(s,e,re.sub(r"_v\d+$","",names[n]),g)
MAIN=collections.Counter(v[3] for v in api.values()).most_common(1)[0][0]
calls=sorted((s,e,n,c) for c,(s,e,n,g) in api.items() if g==MAIN); cs=[x[0] for x in calls]
K={c:(names[sn],d,a,b) for c,sn,d,a,b in db.execute("select correlationId,shortName,deviceId,start,end from CUPTI_ACTIVITY_KIND_KERNEL")}
nv=sorted((s,e,t) for s,e,t,g in db.execute("select start,end,coalesce(text,(select value from StringIds where id=textId)),globalTid from NVTX_EVENTS where end is not null and eventType=59") if g==MAIN)
moe=[(s,e) for s,e,t in nv if t=="moe"]
rw=[(s,e) for s,e,t in nv if t=="res_wait"]; rws=[x[0] for x in rw]
rl=[(s,e) for s,e,t in nv if t=="res_launch"]; rls=[x[0] for x in rl]
# kernel busy intervals per device
busy=collections.defaultdict(list)
for n,d,a,b in K.values(): busy[d].append((a,b))
U={}
for d,v in busy.items():
    v.sort(); out=[]
    for a,b in v:
        if out and a<=out[-1][1]: out[-1][1]=max(out[-1][1],b)
        else: out.append([a,b])
    U[d]=out
US={d:[u[0] for u in U[d]] for d in U}
def idle(d,a,b):
    if b<=a: return 0
    i=max(0,bisect.bisect_right(US[d],a)-1); t=0
    while i<len(U[d]) and U[d][i][0]<b:
        t+=max(0,min(b,U[d][i][1])-max(a,U[d][i][0])); i+=1
    return (b-a)-t
stats=collections.defaultdict(list)
for (ms,me) in moe:
    i=bisect.bisect_left(rws,ms)
    if i>=len(rw) or rw[i][0]>me: continue
    ws,we=rw[i]
    j=bisect.bisect_left(rls,we)
    if j>=len(rl) or rl[j][0]>me: continue
    ls,le=rl[j]
    # topk kernel: last route_topk_kernel launched in [ms, ws)
    a=bisect.bisect_left(cs,ms); topk=None; first=None
    while a<len(calls) and calls[a][0]<ws:
        c=calls[a][3]
        if c in K and K[c][0]=="route_topk_kernel": topk=K[c]
        a+=1
    a=bisect.bisect_left(cs,we)
    firstk={}
    while a<len(calls) and calls[a][0]<le:
        c=calls[a][3]
        if c in K and K[c][1] not in firstk: firstk[K[c][1]]=(K[c],calls[a][0])
        a+=1
    if not topk: continue
    d=topk[1]
    stats["wait_us"].append((we-ws)/1e3)
    stats["topk_end_to_wake_us"].append((we-topk[3])/1e3)
    if d in firstk:
        k,launch=firstk[d]
        stats["wake_to_first_launch_us"].append((launch-we)/1e3)
        stats["topk_end_to_first_expert_start_us"].append((k[2]-topk[3])/1e3)
        stats["owner_idle_topk_end_to_expert_start_us"].append(idle(d,topk[3],k[2])/1e3)
        stats["owner_idle_wake_to_expert_start_us"].append(idle(d,we,k[2])/1e3)
for k,v in stats.items():
    v.sort(); n=len(v)
    print(f"{k:45} n={n} mean {sum(v)/n:7.1f} p10 {v[n//10]:7.1f} p50 {v[n//2]:7.1f} p90 {v[9*n//10]:7.1f}")
