#!/usr/bin/env python3
"""What-if for lever 1 of docs/notes/c1-levers-2026-12-06.md (shared expert on the peer).

Reads an nsys SQLite export read-only (standard library only). For every decode MoE layer it
measures, relative to the owner's route_topk end: the shared expert (busy, span, end), the route/x
staging copies, both descriptor builds (host launch and start), both expert passes, the collect copy
and the owner's finish. It then models the layer's ready time (max of the owner's pass end and the
collected peer pass) for: today (validates the model against the measurement), N1 (early staging),
L1 (N1 + the shared expert on the peer before its build, or after its pass, with a larger collect),
the per-layer oracle min(N1, L1) and a host predictor.

usage: nsys_shared_peer_whatif.py X.sqlite [collect_extra_us=3.7] [collect_cap_us=inf]
"""
import sqlite3, sys, bisect, statistics as st, collections
db = sys.argv[1]
COLLECT_EXTRA = float(sys.argv[2]) if len(sys.argv) > 2 else 3.7  # us: batch*H*4 more collect bytes
CD_CAP = float(sys.argv[3]) if len(sys.argv) > 3 else 1e9
c = sqlite3.connect('file:' + db + '?mode=ro', uri=True)
S = dict(c.execute("select id,value from StringIds"))
api = dict(c.execute("select correlationId,end from CUPTI_ACTIVITY_KIND_RUNTIME"))
ks = [(s, e, d, S[n], cid) for s, e, d, n, cid in c.execute(
    "select start,end,deviceId,shortName,correlationId from CUPTI_ACTIVITY_KIND_KERNEL order by start")]
cps = [(s, e, d, b, k, sd) for s, e, d, b, k, sd in c.execute(
    "select start,end,deviceId,bytes,copyKind,srcDeviceId from CUPTI_ACTIVITY_KIND_MEMCPY order by start")]
devs = sorted({k[2] for k in ks})
byd = {d: [k for k in ks if k[2] == d] for d in devs}
starts = {d: [k[0] for k in byd[d]] for d in devs}
p2p = [x for x in cps if x[4] == 10]
p2ps = [x[0] for x in p2p]
SH = {"prepare", "mx_project", "mx_sum", "shared_swiglu"}
rows = []
topks = [k for k in ks if k[3] == "route_topk_kernel"]
for tk in topks:
    own = tk[2]; peer = [d for d in devs if d != own][0]
    t0 = tk[1]
    L = byd[own]; i = bisect.bisect_right(starts[own], tk[0])
    sh = []; bo = None
    while i < len(L) and L[i][0] < t0 + 3000e3:
        k = L[i]
        if k[3].startswith("build_decode"):
            bo = k; break
        if k[3] in SH: sh.append(k)
        i += 1
    if bo is None or not sh: continue
    # owner pass end: last rotate_output on owner before scatter_peer/finish
    ro = None; fin = None
    while i < len(L):
        k = L[i]
        if k[3] == "rotate_output": ro = k
        if k[3] in ("scatter_peer", "finish"): fin = k; break
        if k[3] == "route_topk_kernel": break
        i += 1
    if ro is None or fin is None: continue
    P = byd[peer]; j = bisect.bisect_left(starts[peer], t0 - 50e3)
    bp = None; rp = None
    while j < len(P) and P[j][0] < fin[0]:
        k = P[j]
        if k[3].startswith("build_decode") and k[0] > t0 - 1e3 and bp is None: bp = k
        if bp is not None and k[3] == "rotate_output": rp = k
        j += 1
    # staging copies: P2P copies starting between t0 and owner build start
    a = bisect.bisect_left(p2ps, t0); stg = []
    while a < len(p2p) and p2p[a][0] < bo[0]:
        stg.append(p2p[a]); a += 1
    # collect copy: P2P peer->owner after peer rotate_output, before fin
    col = None
    if rp is not None:
        a = bisect.bisect_left(p2ps, rp[1])
        while a < len(p2p) and p2p[a][0] < fin[0]:
            if p2p[a][5] == peer or p2p[a][2] == own: col = p2p[a]
            a += 1
    r = dict(own=own, sh_busy=sum(k[1] - k[0] for k in sh) / 1e3, sh_end=(sh[-1][1] - t0) / 1e3,
             sh_span=(sh[-1][1] - sh[0][0]) / 1e3, sh_first=(sh[0][0] - t0) / 1e3,
             bo_launch=(api.get(bo[4], bo[0]) - t0) / 1e3, bo_start=(bo[0] - t0) / 1e3,
             o_end=(ro[1] - t0) / 1e3, fin=(fin[0] - t0) / 1e3,
             stg_end=(max(x[1] for x in stg) - t0) / 1e3 if stg else None)
    if bp is not None and rp is not None:
        r.update(bp_launch=(api.get(bp[4], bp[0]) - t0) / 1e3, bp_start=(bp[0] - t0) / 1e3, p_end=(rp[1] - t0) / 1e3,
                 col_end=(col[1] - t0) / 1e3 if col else None)
    rows.append(r)
full = [r for r in rows if "p_end" in r and r["col_end"] is not None and r["stg_end"] is not None]
print(f"layers {len(rows)}  with peer pass + collect {len(full)}  steps ~{len(rows)/40:.0f}")
def stat(name, v):
    v = [x for x in v if x is not None]
    print(f"  {name:38} mean {st.mean(v):7.1f} p50 {st.median(v):7.1f} p10 {sorted(v)[len(v)//10]:7.1f} p90 {sorted(v)[9*len(v)//10]:7.1f}")
for k in ["sh_first", "sh_busy", "sh_span", "sh_end", "stg_end", "bo_launch", "bo_start", "bp_launch", "bp_start", "o_end", "p_end", "col_end", "fin"]:
    stat(k, [r.get(k) for r in full])
stat("P_o = o_end - bo_start", [r["o_end"] - r["bo_start"] for r in full])
stat("P_p = p_end - bp_start", [r["p_end"] - r["bp_start"] for r in full])
stat("collect delay = col_end - p_end", [r["col_end"] - r["p_end"] for r in full])
stat("peer idle: bp_start - stg_end", [r["bp_start"] - r["stg_end"] for r in full])
stat("peer idle after pass: fin - col_end", [r["fin"] - r["col_end"] for r in full])
stat("owner waits peer: col_end - o_end", [r["col_end"] - r["o_end"] for r in full])
# what-if model. ready = max(owner end, collect end) ; finish starts ready + g (back-to-back/hop)
LL = 3.0
res = collections.defaultdict(list)
for r in full:
    Po = r["o_end"] - r["bo_start"]; Pp = r["p_end"] - r["bp_start"]; cd = min(r["col_end"] - r["p_end"], CD_CAP)
    cc = r["stg_end"] - r["sh_end"]  # copy chain after its producer (hop + copies)
    if cc < 0: cc = 6.0
    S_ = r["sh_busy"] + 2.0  # shared busy + back-to-back gaps
    base = max(r["o_end"], r["col_end"])
    # model of today (validates the model)
    o_b = max(r["bo_launch"] + LL, r["sh_end"] + 1.5, r["stg_end"] + 2.4)
    p_b = max(r["bp_launch"] + LL, r["stg_end"] + LL)
    today = max(o_b + Po, p_b + Pp + cd)
    # N1: staging right after top-k (copies overlap the shared expert)
    o_b1 = max(r["bo_launch"] + LL, r["sh_end"] + 1.5)
    p_b1 = max(r["bp_launch"] + LL, cc + LL)
    n1 = max(o_b1 + Po, p_b1 + Pp + cd)
    # L1: N1 + shared expert on the peer, right after its staging copies land, before its build
    o_b2 = max(r["bo_launch"] + LL, 1.5)
    p_b2 = max(r["bp_launch"] + LL, cc + LL + S_)
    l1 = max(o_b2 + Po, p_b2 + Pp + cd + COLLECT_EXTRA)
    # L1 after: shared appended after the peer's routed pass
    l1b = max(o_b2 + Po, p_b1 + Pp + S_ + cd + COLLECT_EXTRA)
    # oracle per layer between N1 and L1 (what an exact host predictor could reach)
    res["measured"].append(base); res["model today"].append(today); res["N1"].append(n1)
    res["L1 shared on peer (before build)"].append(l1); res["L1 shared on peer (after pass)"].append(l1b)
    res["oracle min(N1, L1)"].append(min(n1, l1))
    # host-known predictor: put shared on peer iff the peer's pass was shorter (known job counts ~ P)
    res["predictor (P_o - P_p > S)"].append(l1 if Po - Pp > S_ else n1)
n = len(full); steps = n / 40
print(f"\nwhat-if, MoE-entry-to-ready per layer (us) and ms per step vs model-today (collect extra {COLLECT_EXTRA} us):")
for k, v in res.items():
    d = [a - b for a, b in zip(v, res["model today"])]
    print(f"  {k:36} mean {st.mean(v):7.1f}   delta vs today {sum(d)/steps/1e3:+.2f} ms/step   vs N1 {sum(a-b for a,b in zip(v,res['N1']))/steps/1e3:+.2f}")
