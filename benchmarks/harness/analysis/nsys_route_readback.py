#!/usr/bin/env python3
"""usage: nsys_route_readback.py <sqlite> [range=res_wait]
Splits the route read-back block (NVTX range `res_wait` on the engine thread, DS4_NVTX=1) into GPU wait and API
overhead. For every blocking call inside the range (cudaEventSynchronize, cudaStreamSynchronize, cudaMemcpy):
  - event syncs: the awaited event's latest record before the call (CUPTI CUDA_EVENT rows, linked by eventId)
    gives the stream; the last kernel/copy/memset launched on that stream before the record is the awaited work;
  - cudaMemcpy (synchronous): the copy itself is the awaited work (its stream's prior work runs first).
  wait     = time from the call's start until the awaited work ends (0 if it had already ended)
  overhead = the rest of the call (call return after the work ended: API + wake-up latency)
Also: host time in the range outside blocking calls, the awaited kernel names, and the share already done.
Steps are counted from gather_embed (once per target pass per GPU)."""
import bisect, collections, sqlite3, sys

db = sqlite3.connect(sys.argv[1]); RANGE = sys.argv[2] if len(sys.argv) > 2 else "res_wait"
names = dict(db.execute("select id,value from StringIds"))
steps = max(c for (c,) in db.execute("select count(*) from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.shortName=s.id where s.value='gather_embed' group by deviceId"))
rt = db.execute("select start,end,nameId,globalTid,correlationId from CUPTI_ACTIVITY_KIND_RUNTIME").fetchall()
main = collections.Counter(r[3] for r in rt).most_common(1)[0][0]
api_start = {}
best = {}
for s, e, n, g, c in rt:
    if c not in api_start or s < api_start[c]:
        api_start[c] = s
    if g == main and (c not in best or e - s > best[c][1] - best[c][0]):
        best[c] = (s, e, names[n].split("_v")[0], c)
calls = sorted(best.values()); cs = [x[0] for x in calls]
nv = sorted((s, e) for s, e, t, g in db.execute(
    "select start,end,coalesce(text,(select value from StringIds where id=textId)),globalTid from NVTX_EVENTS where end is not null and eventType=59")
    if g == main and t == RANGE)
# GPU ops per (device, stream), ordered by launch API start
ops = collections.defaultdict(list)
for s, e, d, st, c, n in db.execute("select k.start,k.end,k.deviceId,k.streamId,k.correlationId,s.value from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.shortName=s.id"):
    ops[(d, st)].append((api_start.get(c, s), e, n))
for tbl, label in (("CUPTI_ACTIVITY_KIND_MEMCPY", "memcpy"), ("CUPTI_ACTIVITY_KIND_MEMSET", "memset")):
    for s, e, d, st, c in db.execute(f"select start,end,deviceId,streamId,correlationId from {tbl}"):
        ops[(d, st)].append((api_start.get(c, s), e, label))
for k in ops:
    ops[k].sort()
opkeys = {k: [x[0] for x in v] for k, v in ops.items()}
copy_by_corr = {c: (s, e) for s, e, c in db.execute("select start,end,correlationId from CUPTI_ACTIVITY_KIND_MEMCPY")}
# event records: eventId -> sorted (record api start, device, stream)
rec = collections.defaultdict(list)
for d, st, c, ev in db.execute("select deviceId,streamId,correlationId,eventId from CUPTI_ACTIVITY_KIND_CUDA_EVENT"):
    rec[ev].append((api_start.get(c, 0), d, st))
for v in rec.values():
    v.sort()
sync_ev = {c: ev for c, ev in db.execute("select correlationId,eventId from CUPTI_ACTIVITY_KIND_SYNCHRONIZATION where syncType=1")}

BLOCK = ("cudaEventSynchronize", "cudaStreamSynchronize", "cudaMemcpy", "cudaDeviceSynchronize")
tot_range = tot_call = tot_wait = tot_over = 0; ncall = collections.Counter(); done_before = unresolved = 0
awaited = collections.Counter(); prev = collections.Counter(); split = [0, 0]; awaited_t = collections.Counter(); over_list = []
for s, e in nv:
    tot_range += e - s
    i = bisect.bisect_left(cs, s)
    while i < len(calls) and calls[i][0] < e:
        a0, a1, nm, c = calls[i]; i += 1
        if nm not in BLOCK:
            continue
        ncall[nm] += 1; span = a1 - a0; tot_call += span
        end = None; what = None
        if nm == "cudaEventSynchronize" and c in sync_ev and sync_ev[c] in rec:
            r = rec[sync_ev[c]]; j = bisect.bisect_left(r, (a0, 1 << 62, 0)) - 1
            if j >= 0:
                t_rec, d, st = r[j]; k = bisect.bisect_left(opkeys.get((d, st), []), t_rec) - 1
                if k >= 0:
                    end, what = ops[(d, st)][k][1], ops[(d, st)][k][2]
                    if what == "memcpy" and k >= 1:  # the route copy: split at the end of the op before it
                        pend, pname = ops[(d, st)][k - 1][1], ops[(d, st)][k - 1][2]
                        prev[pname] += 1
                        split[0] += min(max(pend - a0, 0), a1 - a0)
                        split[1] += min(max(end - max(pend, a0), 0), a1 - a0)
        elif nm == "cudaMemcpy" and c in copy_by_corr:
            end, what = copy_by_corr[c][1], "memcpy (sync)"
        if end is None:
            unresolved += 1; tot_over += span; over_list.append(span); continue
        w = min(max(end - a0, 0), span); tot_wait += w; tot_over += span - w; over_list.append(span - w)
        done_before += end <= a0; awaited[what] += 1; awaited_t[what] += w
ms = lambda x: x / 1e6 / steps
print(f"steps={steps}  range {RANGE}: {ms(tot_range):.2f} ms/step ({len(nv)/steps:.1f}/step)")
print(f"  blocking calls: {ms(tot_call):.2f} ms/step  " + ", ".join(f"{k} {v/steps:.1f}/step" for k, v in ncall.items()))
print(f"    GPU wait (call start -> awaited work end): {ms(tot_wait):.2f} ms/step")
print(f"    API overhead (awaited work end -> return):  {ms(tot_over):.2f} ms/step  (unresolved calls counted here: {unresolved/steps:.1f}/step)")
over_list.sort()
if over_list:
    q = lambda p: over_list[min(len(over_list) - 1, int(p * len(over_list)))] / 1e3
    print(f"    overhead per call: median {q(.5):.1f} us, p90 {q(.9):.1f} us; awaited work already done at call: {done_before/max(sum(ncall.values()),1)*100:.0f}%")
print(f"  host time in range outside blocking calls: {ms(tot_range - tot_call):.2f} ms/step")
print("  awaited op (last op on the event's stream before the record): count/step, wait ms/step")
for k, v in awaited.most_common(8):
    print(f"    {k[:40]:40} {v/steps:6.1f} {ms(awaited_t[k]):6.2f}")
if prev:
    print(f"  route copies: wait until the op before the copy ends {ms(split[0]):.2f} ms/step, then copy + gap {ms(split[1]):.2f} ms/step")
    print("  op before the route copy:", ", ".join(f"{k} {v/steps:.1f}/step" for k, v in prev.most_common(4)))
