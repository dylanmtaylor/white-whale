#!/usr/bin/env python3
"""Lever 2 of docs/notes/c1-levers-2026-12-06.md: the hyper-connection tail after each fused residual boundary.

Reads an nsys SQLite export read-only (standard library only). For every expand_prepare kernel followed
by stable_dot, mx_sum, mix_update (the HC projection, its split sum and the deferred mix update) it
measures the time from expand_prepare's end to the next main-stream kernel, and what it would be with
the tail on a side stream: max(1 us, the next kernel's host launch + 3 us of extra API calls + 2 us).

usage: nsys_hc_tail.py X.sqlite
"""
import sqlite3, sys, statistics as st, collections
db = sys.argv[1]
c = sqlite3.connect('file:' + db + '?mode=ro', uri=True)
S = dict(c.execute("select id,value from StringIds"))
api = {cid: (s, e) for cid, s, e in c.execute("select correlationId,start,end from CUPTI_ACTIVITY_KIND_RUNTIME")}
ks = [(s, e, d, S[n], cid, st_) for s, e, d, n, cid, st_ in c.execute(
    "select start,end,deviceId,shortName,correlationId,streamId from CUPTI_ACTIVITY_KIND_KERNEL order by start")]
devs = sorted({k[2] for k in ks})
nsteps = sum(1 for k in ks if k[3] == 'gather_embed' and k[2] == devs[0]) - 1
out = collections.defaultdict(list)
for d in devs:
    L = [k for k in ks if k[2] == d]
    for i, k in enumerate(L):
        if k[3] not in ('expand_prepare', 'expand_prepare_v2'): continue
        seq = L[i + 1:i + 5]
        names = [x[3] for x in seq]
        if names[:3] != ['stable_dot', 'mx_sum', 'mix_update']: out['other'].append(names); continue
        nxt = seq[3]
        mu = seq[2]
        today = (nxt[0] - k[1]) / 1e3
        busy = sum(x[1] - x[0] for x in seq[:3]) / 1e3
        launch_end = api.get(nxt[4], (0, 0))[1]
        # side stream: next kernel starts after expand_prepare end + 1 us back-to-back, or its host launch + 2 us
        # (+3 us host for the extra event/stream API calls before it is issued)
        after = max(1.0, (launch_end + 3e3 + 2e3 - k[1]) / 1e3)
        out['today'].append(today); out['busy'].append(busy); out['after'].append(min(after, today))
        out['next:' + nxt[3]].append(today - min(after, today))
for key in ('today', 'busy', 'after'):
    v = out[key]
    print(f"{key:8} n {len(v)} per step {len(v)/nsteps:.1f}  mean {st.mean(v):6.2f} us  p50 {st.median(v):6.2f}  sum {sum(v)/nsteps/1e3:.3f} ms/step")
print(f"saving (today - after): {(sum(out['today'])-sum(out['after']))/nsteps/1e3:.3f} ms/step over {nsteps} steps")
for k, v in sorted(out.items(), key=lambda kv: -len(kv[1])):
    if k.startswith('next:'):
        print(f"   next kernel {k[5:]:28} n/step {len(v)/nsteps:5.1f}  saving mean {st.mean(v):5.2f} us  sum {sum(v)/nsteps/1e3:.3f} ms/step")
print("non-matching sequences:", collections.Counter(tuple(x) for x in out['other']).most_common(3))
