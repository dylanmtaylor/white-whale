#!/usr/bin/env python3
"""usage: nsys_c1_next.py <sqlite> [tail|balance|all]

Companion to nsys_idle_ledger.py (--pairs) for docs/notes/c1-next-levers-2026-12-06.md. Standard library
only; opens the export read-only. Light-trace WW_NVTX=1 decode captures (resident TP2, layers 0-19
on device 0, 20-39 on device 1, drafter on device 1).

tail     The step tail (layer-39 `finish` on device 1 -> next device-0 `gather_embed`), split at
         T1 end of the target sample read-back (first <= 4 KiB D2H on device 1 after the finish),
         T2 the drafter's `gather_embed` (device 1), T3 the first `markov_parts`, T4 the last D2H
         before the next target `gather_embed`, T5 that `gather_embed`. Per sub-phase: wall, busy per
         device, both-idle; kernel time per (sub-phase, device, name); host API time per sub-phase;
         and the both-idle gaps of the tail keyed by (sub-phase, kernel before, kernel after, copies
         in flight).
balance  Collect hop balance per MoE layer (WW_HOP_FUSION=...,collect, push mode): u = owner's last
         `rotate_output` end - the peer's collect `hop_push_kernel` end (u > 0: the owner is the late
         side, the poller returns at once). Prints the distribution and, from it, the per-step
         gain of shortening the owner chain, the peer chain or both by d us (per-layer max model:
         layer end = max(owner, peer)), and of moving d us from the owner to the peer.
         Also: the collect poller span distribution and the host-gated part of the gaps on the
         MoE chain (launch API end later than the stream predecessor's end).
"""
import bisect, collections, re, sqlite3, sys

if len(sys.argv) < 2:
    sys.exit(__doc__)
PATH = sys.argv[1]; MODE = sys.argv[2] if len(sys.argv) > 2 else "all"
db = sqlite3.connect(f"file:{PATH}?mode=ro", uri=True)
names = dict(db.execute("select id,value from StringIds"))
K = sorted((s, e, d, names[n], st, c) for s, e, d, n, st, c in db.execute(
    "select start,end,deviceId,shortName,streamId,correlationId from CUPTI_ACTIVITY_KIND_KERNEL"))
C = sorted(db.execute("select start,end,deviceId,copyKind,bytes,correlationId from CUPTI_ACTIVITY_KIND_MEMCPY"))
api = {c: (s, e, re.sub(r"_v[0-9]+$", "", names[n]), g) for s, e, n, c, g in db.execute(
    "select start,end,nameId,correlationId,globalTid from CUPTI_ACTIVITY_KIND_RUNTIME")}
MAIN = collections.Counter(v[3] for v in api.values()).most_common(1)[0][0]
calls = sorted((s, e, n) for s, e, n, g in api.values() if g == MAIN)
NEUTRAL = ("cudaGetDevice", "cudaSetDevice", "cuKernelGetName", "cudaGetLastError", "cudaPeekAtLastError")
print(PATH)

def union(iv):
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out

def tail():
    ge0 = [k for k in K if k[2] == 0 and k[3] == "gather_embed"]
    ge1 = [k for k in K if k[2] == 1 and k[3] == "gather_embed"]; ge1s = [k[0] for k in ge1]
    fin1 = [k for k in K if k[2] == 1 and k[3] == "finish"]; fin1s = [k[0] for k in fin1]
    mk = [k for k in K if k[3] == "markov_parts"]; mks = [k[0] for k in mk]
    d2h = [c for c in C if c[3] == 2 and c[2] == 1 and c[4] <= 4096]; d2hs = [c[0] for c in d2h]
    names_ph = ["T1 head + sampling (layer-39 finish end -> sample read-back end)",
                "T2 host commit + drafter state update (-> drafter gather_embed)",
                "T3 drafter forward, 3 MTP stages + drafter head (-> first markov_parts)",
                "T4 drafter select + proposal read-back (-> last D2H end)",
                "T5 plan / begin_verify (-> next target gather_embed, device 0)"]
    P = collections.Counter(); KN = collections.Counter(); HA = collections.Counter()
    GAP = collections.Counter(); GAPN = collections.Counter(); n = 0
    for i in range(len(ge0) - 1):
        g = ge0[i + 1][0]; gprev = ge0[i][0]
        j = bisect.bisect_left(ge1s, g) - 1
        if j < 0 or ge1[j][0] < gprev:
            continue
        gd = ge1[j][0]
        f = bisect.bisect_left(fin1s, gd) - 1
        if f < 0 or fin1[f][0] < gprev:
            continue
        m0 = fin1[f][1]
        q = bisect.bisect_left(d2hs, m0)
        if q >= len(d2h) or d2h[q][0] > gd:
            continue
        m1 = d2h[q][1]
        r = bisect.bisect_left(mks, gd)
        if r >= len(mk) or mk[r][0] > g:
            continue
        m3 = mk[r][0]
        m4 = max([c[1] for c in C if c[3] == 2 and m3 < c[0] < g] or [m3])
        marks = list(zip(names_ph, [m0, m1, gd, m3, m4], [m1, gd, m3, m4, g]))
        n += 1
        ks = [k for k in K if k[1] > m0 and k[0] < g]
        for nm, a, b in marks:
            P[(nm, "wall")] += b - a
            for d in (0, 1):
                P[(nm, f"dev{d}")] += sum(e - s for s, e in union([(max(k[0], a), min(k[1], b)) for k in ks if k[2] == d and k[1] > a and k[0] < b]))
            P[(nm, "both")] += (b - a) - sum(e - s for s, e in union([(max(k[0], a), min(k[1], b)) for k in ks if k[1] > a and k[0] < b]))
        for s, e, d, kn, st, c in ks:
            ph = [nm for nm, a, b in marks if a <= s < b]
            if ph:
                KN[(ph[0][:2], d, kn)] += min(e, g) - max(s, m0)
        for s, e, nm in calls:
            if e > m0 and s < g and nm not in NEUTRAL:
                ph = [x for x, a, b in marks if a <= s < b]
                if ph:
                    HA[(ph[0][:2], nm)] += min(e, g) - max(s, m0)
        busy = union([(max(k[0], m0), min(k[1], g)) for k in ks])
        t = m0
        for s, e in busy + [[g, g]]:
            if s > t:
                nx = next((k[3] for k in ks if k[0] >= s - 1), "gather_embed (next step)")
                prv = [k for k in ks if k[1] <= t + 1]
                pv = max(prv, key=lambda k: k[1])[3] if prv else "-"
                cps = ",".join(sorted({f"{ {1: 'H2D', 2: 'D2H', 8: 'D2D', 10: 'P2P'}.get(c[3], c[3])}:{c[4]}" for c in C if c[1] > t and c[0] < s}))
                ph = next(x for x, a, b in marks if a <= s < b or x == names_ph[-1])[:2]
                GAP[(ph, pv, nx, cps)] += s - t; GAPN[(ph, pv, nx, cps)] += 1
            t = max(t, e)
    if not n:
        print("no tail windows found"); return
    us = lambda v: v / n / 1e3
    print(f"\n== step tail, {n} steps (us per step)")
    print(f"   {'sub-phase':72} {'wall':>7} {'dev0':>7} {'dev1':>7} {'both idle':>9}")
    for nm in names_ph:
        print(f"   {nm:72} {us(P[(nm, 'wall')]):7.1f} {us(P[(nm, 'dev0')]):7.1f} {us(P[(nm, 'dev1')]):7.1f} {us(P[(nm, 'both')]):9.1f}")
    print(f"   {'total':72} {us(sum(P[(x, 'wall')] for x in names_ph)):7.1f} {us(sum(P[(x, 'dev0')] for x in names_ph)):7.1f} "
          f"{us(sum(P[(x, 'dev1')] for x in names_ph)):7.1f} {us(sum(P[(x, 'both')] for x in names_ph)):9.1f}")
    print("\n== tail kernels (us per step, kernel time) by sub-phase, device, name (>= 2 us)")
    for (ph, d, kn), v in sorted(KN.items(), key=lambda x: (x[0][0], -x[1])):
        if us(v) >= 2:
            print(f"   {ph} dev{d} {kn:34} {us(v):8.1f}")
    print("\n== host API time in the tail (us per step) by sub-phase (>= 2 us)")
    for (ph, nm), v in sorted(HA.items(), key=lambda x: (x[0][0], -x[1])):
        if us(v) >= 2:
            print(f"   {ph} {nm:34} {us(v):8.1f}")
    print("\n== both-idle gaps in the tail by (sub-phase, kernel before -> kernel after, copies in flight), us per step (>= 2 us)")
    for k, v in GAP.most_common(30):
        if us(v) >= 2:
            print(f"   {k[0]} {k[1][:24]:24} -> {k[2][:24]:24} {k[3][:44]:44} {us(v):7.1f} ({GAPN[k]/n:4.1f}/step)")

def balance():
    S = sorted(K, key=lambda k: (k[2], k[4], k[0]))
    polls = []; pushes = {0: [], 1: []}
    for a, b in zip(S, S[1:]):
        if a[2] == b[2] and a[4] == b[4] and a[3] == "rotate_output":
            if b[3] == "hop_poll_kernel" and b[0] - a[1] < 5000:
                polls.append((a[2], a[1], b[0], b[1]))
            if b[3] == "hop_push_kernel" and b[0] - a[1] < 20000:
                pushes[a[2]].append((b[1], a[1]))
    for d in pushes:
        pushes[d].sort()
    if not polls or not any(pushes.values()):
        print("\n== collect balance: no fused collect in this capture (control)")
    else:
        span = sorted((pe - ps) / 1e3 for _, _, ps, pe in polls); n = len(span)
        q = lambda v, p: v[int(p * (len(v) - 1))]
        print(f"\n== collect poller span (owner legacy stream, after its rotate_output): {n} layer passes")
        print(f"   p10/p25/p50/p75/p90 {[round(q(span, p), 1) for p in (.1, .25, .5, .75, .9)]} us, mean {sum(span)/n:.1f}; "
              f"< 5 us (flag already set: owner late) {sum(1 for x in span if x < 5)/n:.1%}")
        U = []
        for d, own_end, ps, pe in polls:
            P = pushes[1 - d]; i = bisect.bisect_right(P, (pe + 500,)) - 1
            if i < 0 or pe - P[i][0] > 200000:
                continue
            U.append((own_end - P[i][0]) / 1e3)
        U.sort(); ns = len(U) / 40
        late = [u for u in U if u > 0]
        print(f"   u = owner pass end - peer collect push end: p10/p25/p50/p75/p90 {[round(q(U, p), 1) for p in (.1, .25, .5, .75, .9)]} us; "
              f"owner late in {len(late)/len(U):.1%} of layers, by {sum(late)/max(1, len(late)):.1f} us mean "
              f"({sum(late)/ns/1e3:.3f} ms per step)")
        print("   per-layer max model, ms per step (layer end = max(owner, peer)):")
        for dl in (3, 5, 8, 10, 15, 25, 37):
            go = sum(max(u, 0) - max(u - dl, 0) for u in U) / ns / 1e3
            gp = sum(max(u, 0) - max(u, -dl) for u in U) / ns / 1e3
            mv = sum(max(u, 0) - max(u - dl, dl) for u in U) / ns / 1e3
            orc = sum(max(0, max(u, 0) - max(u - dl, dl)) for u in U) / ns / 1e3
            print(f"      d = {dl:2d} us: owner chain -d {-go:+.3f} | peer chain -d {-gp:+.3f} | both -d {-dl * len(U) / ns / 1e3:+.3f} "
                  f"| move d owner->peer always {-mv:+.3f}, per-layer oracle {-orc:+.3f}")
    # host-gated part of same-stream gaps on the MoE chain
    S = sorted(K, key=lambda k: (k[2], k[4], k[0]))
    agg = collections.defaultdict(list)
    steps = max(1, sum(1 for k in K if k[2] == 0 and k[3] == "gather_embed") - 1)
    for a, b in zip(S, S[1:]):
        if a[2] != b[2] or a[4] != b[4]:
            continue
        gap = (b[0] - a[1]) / 1e3
        if gap < 0 or gap > 200 or b[5] not in api:
            continue
        hostlate = max(0, (api[b[5]][1] - a[1]) / 1e3)
        if b[3] in ("build_decode_descriptors_fast", "rotate_input", "project", "prepare", "hop_poll_kernel", "scatter_peer", "finish") or a[3] == "route_topk_kernel":
            agg[(a[3], b[3])].append((gap, min(gap, hostlate)))
    print("\n== same-stream gaps on the MoE chain: mean gap and its host-gated part (launch API returned after the predecessor ended)")
    for k, v in sorted(agg.items(), key=lambda x: -sum(g for g, _ in x[1])):
        if len(v) / steps < 10:
            continue
        print(f"   {k[0][:28]:28} -> {k[1][:28]:28} {len(v)/steps:5.1f}/step  gap {sum(g for g, _ in v)/len(v):5.1f} us, "
              f"host-gated {sum(h for _, h in v)/len(v):5.1f} us  ({sum(g for g, _ in v)/steps/1e3:.3f} / {sum(h for _, h in v)/steps/1e3:.3f} ms per step)")

if MODE in ("tail", "all"):
    tail()
if MODE in ("balance", "all"):
    balance()
