import sqlite3, collections, sys, bisect, re
db = sys.argv[1]; s0 = int(sys.argv[2]); ns = int(sys.argv[3])
c = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
S = dict(c.execute("select id,value from StringIds"))
devs = [r[0] for r in c.execute("select distinct deviceId from CUPTI_ACTIVITY_KIND_KERNEL order by 1")]
ge = c.execute("select k.start,k.correlationId from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName "
               "where s.value='gather_embed' and k.deviceId=? order by k.start", (devs[0],)).fetchall()
R = dict(c.execute("select correlationId,start from CUPTI_ACTIVITY_KIND_RUNTIME"))
hg = sorted(R[g[1]] for g in ge if g[1] in R)
T0, T1 = hg[s0], hg[s0 + ns]
N = c.execute("select start,end,textId,text from NVTX_EVENTS where start between ? and ? and end is not null order by start",
              (T0 - 5_000_000, T1)).fetchall()
def name(n): return S.get(n[2]) if n[2] is not None else n[3]
iv = collections.defaultdict(list)
for n in N: iv[name(n)].append((n[0], n[1]))
att_s = [a[0] for a in iv['attention']]
def inr(nm, t):
    v = iv[nm]; j = bisect.bisect_right(v, (t, 1 << 62)) - 1
    return j >= 0 and v[j][0] <= t <= v[j][1]
def where(t):
    j = bisect.bisect_right(hg, t) - 1
    lo = bisect.bisect_left(att_s, hg[j]); hi = bisect.bisect_right(att_s, t)
    L = hi - lo - 1
    for p in ('router_wait', 'routes', 'ep_groups', 'res_wait', 'res_acquire', 'res_launch', 'res_finish', 'attention', 'moe'):
        if inr(p, t): return L, p
    return L, 'outside'
API = c.execute("select r.start,r.end,s.value,r.correlationId from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on s.id=r.nameId "
                "where r.start between ? and ? and (s.value like 'cudaEventSynchronize%' or s.value like 'cudaMemcpy\\_v%' escape '\\' "
                "or s.value = 'cudaMemcpy' or s.value like 'cudaStreamSynchronize%' or s.value like 'cudaDeviceSynchronize%')",
                (T0, T1)).fetchall()
M = {r[0]: (r[1], r[2]) for r in c.execute("select correlationId,copyKind,bytes from CUPTI_ACTIVITY_KIND_MEMCPY")}
agg = collections.defaultdict(lambda: [0, 0.0])
seen=set()
for s, e, n, corr in API:
    if corr in seen: continue
    seen.add(corr)
    L, p = where(s)
    Lc = 'L%d' % L if L in (0, 1, 13, 14, 19, 20, 39, 40) or L < 0 else 'Lother'
    if L >= 39 and p == 'outside': Lc = 'tail'
    ck = M.get(corr)
    key = (n.split('_v')[0], p, Lc, ('ck%d/%dB' % ck) if ck else '')
    agg[key][0] += 1; agg[key][1] += (e - s) / 1000
for k, v in sorted(agg.items(), key=lambda x: -x[1][1]):
    print(f"{k[0]:22s} {k[1]:12s} {k[2]:7s} {k[3]:14s} {v[0] / ns:6.2f}/step {v[1] / ns:8.1f} us/step")
