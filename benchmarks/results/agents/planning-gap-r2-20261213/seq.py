import sqlite3, collections, sys, bisect
db = sys.argv[1]; stepi = int(sys.argv[2]); layers = [int(x) for x in sys.argv[3].split(',')]
c = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
S = dict(c.execute("select id,value from StringIds"))
ge = c.execute("select k.start from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName "
               "where s.value='gather_embed' order by k.start").fetchall()
devs = [r[0] for r in c.execute("select distinct deviceId from CUPTI_ACTIVITY_KIND_KERNEL order by 1")]
ge0 = [r[0] for r in c.execute("select k.start from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName "
               "where s.value='gather_embed' and k.deviceId=? order by k.start", (devs[0],))]
t0, t1 = ge0[stepi], ge0[stepi + 1]
K = c.execute("select start,end,deviceId,streamId,correlationId,shortName,gridX,gridY,gridZ from CUPTI_ACTIVITY_KIND_KERNEL "
              "where start between ? and ? order by start", (t0 - 20_000_000, t1 + 5_000_000)).fetchall()
R = {r[0]: r[1] for r in c.execute("select correlationId,start from CUPTI_ACTIVITY_KIND_RUNTIME where start between ? and ?",
                                    (t0 - 20_000_000, t1 + 1_000_000))}
N = c.execute("select start,end,textId,text from NVTX_EVENTS where start between ? and ? order by start",
              (t0 - 20_000_000, t1)).fetchall()
def name(n): return S.get(n[2]) if n[2] is not None else n[3]
att = [n for n in N if name(n) == 'attention' and n[0] < t1][-40:]
moe = [m for m in N if name(m) == 'moe' and m[0] >= att[0][0]][:40]
sub = [n for n in N if name(n) in ('res_wait', 'res_acquire', 'res_launch', 'res_finish', 'router_wait', 'routes',
                                   'ep_groups', 'ep_hot', 'ep_cold') and n[0] >= att[0][0]]
astarts = [a[0] for a in att]
def where(ts):
    for i, a in enumerate(att):
        if a[0] <= ts <= a[1]: return (i, 'attn')
    for i, m in enumerate(moe):
        if m[0] <= ts <= m[1]:
            for s in sub:
                if s[0] <= ts <= s[1]: return (i, name(s))
            return (i, 'moe')
    i = bisect.bisect(astarts, ts) - 1
    if i >= 39 and ts > moe[-1][1]: return (40, 'tail')
    return (i, 'between' if i >= 0 else 'pre')
rows = []
for k in K:
    r = R.get(k[4])
    if r is None or r < att[0][0] - 3_000_000 or r >= t1: continue
    L, ph = where(r)
    rows.append((L, ph, k[2], k[3], S[k[5]], (k[1] - k[0]) / 1000, k[0], r, (k[6], k[7], k[8])))
for L in layers:
    print(f"== layer {L}")
    lr = sorted([x for x in rows if x[0] == L], key=lambda x: x[7])
    for x in lr: print(f"  {x[1]:12s} d{x[2]} s{x[3]:<3} {x[4]:34s} {x[5]:7.1f}us grid{x[8]}")
print(collections.Counter(x[1] for x in rows), len(rows))
if '--tail' in sys.argv:
    lr = sorted([x for x in rows if x[0] in (40, -1)], key=lambda x: x[7])
    for x in lr: print(f"  {x[1]:12s} d{x[2]} s{x[3]:<3} {x[4]:34s} {x[5]:7.1f}us grid{x[8]}")
