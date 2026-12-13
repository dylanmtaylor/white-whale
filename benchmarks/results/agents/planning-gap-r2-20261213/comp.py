import sqlite3, collections, sys, bisect, re
db = sys.argv[1]; s0 = int(sys.argv[2]); ns = int(sys.argv[3])
c = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
S = dict(c.execute("select id,value from StringIds"))
devs = [r[0] for r in c.execute("select distinct deviceId from CUPTI_ACTIVITY_KIND_KERNEL order by 1")]
ge0 = [r[0] for r in c.execute("select k.start from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName "
               "where s.value='gather_embed' and k.deviceId=? order by k.start", (devs[0],))]
T0, T1 = ge0[s0], ge0[s0 + ns]
K = c.execute("select start,end,deviceId,streamId,correlationId,shortName from CUPTI_ACTIVITY_KIND_KERNEL "
              "where start between ? and ? order by start", (T0 - 30_000_000, T1 + 5_000_000)).fetchall()
R = {r[0]: r[1] for r in c.execute("select correlationId,start from CUPTI_ACTIVITY_KIND_RUNTIME where start between ? and ?",
                                    (T0 - 30_000_000, T1 + 1_000_000))}
N = c.execute("select start,end,textId,text from NVTX_EVENTS where start between ? and ? order by start",
              (T0 - 30_000_000, T1)).fetchall()
def name(n): return S.get(n[2]) if n[2] is not None else n[3]
iv = collections.defaultdict(list)
for n in N:
    if n[1] is not None: iv[name(n)].append((n[0], n[1]))
for k in iv: iv[k].sort()
def inr(nm, t):
    v = iv[nm]; j = bisect.bisect_right(v, (t, 1 << 62)) - 1
    return j >= 0 and v[j][0] <= t <= v[j][1]
host_ge = sorted(R[k[4]] for k in K if S[k[5]] == 'gather_embed' and k[2] == devs[0] and k[4] in R)
def phase(t):
    if inr('attention', t): return 'attn'
    if inr('moe', t):
        for p in ('res_wait', 'res_acquire', 'res_launch', 'res_finish'):
            if inr(p, t): return p
        return 'moe'
    return 'other'
def comp(nm, ph):
    if nm.startswith('hop_'): return 'hop push/poll/signal/interleave'
    if ph == 'attn':
        if nm in ('prepare', 'mx_project', 'mx_sum'): return 'attn dense proj + split-K sum'
        if nm in ('normalize_rows_v2', 'qkv_prep'): return 'norm / QKV prep'
        if nm == 'window_out_rot': return 'attn tail (window_out_rot)'
        return 'attention core / indexer / compressor'
    if ph == 'moe':
        if nm in ('stable_dot',) or nm == 'route_topk_kernel': return 'router (dot + top-k)'
        if nm in ('prepare', 'mx_project', 'mx_sum', 'shared_swiglu'): return 'shared expert'
        return 'moe entry other'
    if ph in ('res_acquire',): return 'descriptors (res_acquire)'
    if ph in ('res_launch', 'res_finish'):
        if nm in ('finish', 'scatter_peer'): return 'collect epilogue (scatter/finish)'
        return 'expert pass'
    return 'residual / HC / between / tail'
gpu = collections.defaultdict(float); cnt = collections.Counter()
for k in K:
    r = R.get(k[4])
    if r is None or r < host_ge[0] or r >= host_ge[-1]: continue
    # restrict to the window of target steps [T0,T1) by launch time
    if not (host_ge[0] <= r < host_ge[min(len(host_ge) - 1, ns)]): continue
    nm = S[k[5]]; ph = phase(r)
    key = (comp(nm, ph), k[2])
    gpu[key] += (k[1] - k[0]) / 1000; cnt[key] += 1
steps = min(len(host_ge) - 1, ns)
comps = sorted({k[0] for k in gpu}, key=lambda x: -sum(gpu[(x, d)] for d in devs))
print(f"steps {steps}; per step (us GPU, launches) per device; /40 = per layer")
for cp in comps:
    row = [f"{cp:42s}"]
    for d in devs:
        row.append(f"d{d} {gpu[(cp, d)] / steps:8.1f} us {cnt[(cp, d)] / steps:6.1f}")
    print('  '.join(row))
