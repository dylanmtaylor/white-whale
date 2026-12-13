#!/usr/bin/env python3
"""usage: nsys_select_phase.py <sqlite> [--dump N]
The drafter's select phase of every decode step, from an nsys capture with CUDA tracing (the drafter windows of
nsys_drafter.py: device-1 `gather_embed` of the drafter up to the target's device-0 `gather_embed`). The select phase
starts at the host launch of the first `markov_parts` and ends at the end of the last device-to-host copy before the
target pass.

nsys records backtraced calls (synchronous copies, event syncs) twice with one correlation id; rows are de-duplicated
here (nsys_drafter.py counted both until 2026-12-13, so session Z's "6 cudaMemcpy" per select are 3 copies).

Per window it reports (means over windows, microseconds):
  host:   the select phase on the host clock (first markov_parts launch -> last copy returned), host time blocked in
          each synchronous copy, split into "waiting for the GPU to reach the copy" and "copy issued -> host returned";
          host time between the copies (the gate and the draw launches);
  device: when device 1 starts the first markov_parts (the forward's GPU tail still running when the host launches
          it), the device-side select span (first markov_parts start -> last copy end), kernel time by family, and
          every idle gap of device 1 inside that span classified by what precedes and follows it.
--dump N prints the raw timeline of window N."""
import collections, sqlite3, sys

db = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
dump = int(sys.argv[sys.argv.index("--dump") + 1]) if "--dump" in sys.argv else None
names = dict(db.execute("select id,value from StringIds"))
rt = db.execute("select start,end,nameId,globalTid,correlationId from CUPTI_ACTIVITY_KIND_RUNTIME order by start").fetchall()
main = collections.Counter(r[3] for r in rt).most_common(1)[0][0]
K = {c: (names[s], d, a, b) for c, s, d, a, b in db.execute(
    "select correlationId,shortName,deviceId,start,end from CUPTI_ACTIVITY_KIND_KERNEL")}
M = {c: (k, n, d, a, b) for c, k, n, d, a, b in db.execute(
    "select correlationId,copyKind,bytes,deviceId,start,end from CUPTI_ACTIVITY_KIND_MEMCPY")}
ev, seen = [], set()
for s, e, n, g, c in rt:
    if g != main:
        continue
    nm = names[n].split("_v")[0]
    if nm == "cuKernelGetName":
        continue
    if c and c in seen:
        continue  # the second row of a backtraced call
    seen.add(c)
    ev.append((s, e, nm, c))

ge = [(i, K[c][1]) for i, (s, e, n, c) in enumerate(ev) if c in K and K[c][0] == "gather_embed"]
FAM = {"markov_parts": "markov_parts", "finish_parts": "finish_parts", "confidence": "confidence",
       "markov_rows_batch": "draw", "score_draft_rows": "draw", "finish_draft_rows": "draw"}
tot = collections.Counter(); hist = collections.defaultdict(list); n = 0
for x, (i, d) in enumerate(ge):
    if d != 1 or x + 1 >= len(ge) or ge[x + 1][1] != 0:
        continue
    seg = ev[i:ge[x + 1][0]]
    fm = next((k for k, r in enumerate(seg) if r[3] in K and K[r[3]][0] == "markov_parts"), None)
    if fm is None:
        continue
    d2h = [k for k, r in enumerate(seg) if r[3] in M and M[r[3]][0] == 2]
    if not d2h or d2h[-1] < fm:
        continue
    last = d2h[-1]
    sel = seg[fm:last + 1]
    n += 1
    h0, h1 = sel[0][0], sel[-1][1]
    g0 = K[sel[0][3]][2]
    g1 = M[sel[-1][3]][4]
    items = []  # device-1 work in the select: (start, end, label)
    for s, e, nm, c in sel:
        if c in K and K[c][1] == 1:
            items.append((K[c][2], K[c][3], FAM.get(K[c][0], "other:" + K[c][0])))
        elif c in M and M[c][2] == 1:
            items.append((M[c][3], M[c][4], f"copy{M[c][0]}"))
    items.sort()
    w = collections.Counter()
    w["host select span"] = h1 - h0
    w["host launch -> device start of markov_parts (forward GPU tail)"] = g0 - h0
    w["device select span (markov_parts start -> last copy end)"] = g1 - g0
    f0 = K[seg[0][3]][2]  # the drafter's gather_embed on device 1
    w["device forward span (drafter gather_embed start -> markov_parts start)"] = g0 - f0
    w["host forward span (gather_embed launch -> markov_parts launch)"] = h0 - seg[0][0]
    hist["sel"].append(g1 - g0)
    hist["tail"].append(g0 - h0)
    for a, b, lb in items:
        w["busy " + lb] += b - a
    # idle gaps on device 1 inside the device span, labelled prev->next
    cur, prev = g0, "start"
    for a, b, lb in items:
        if a > cur:
            w[f"idle {prev} -> {lb}"] += a - cur
        cur, prev = max(cur, b), lb
    copies = [r for r in sel if r[3] in M and r[2] == "cudaMemcpy"]
    w["copies (synchronous)"] = len(copies)
    w["draw rows (markov_rows_batch launches)"] = sum(1 for r in sel if r[3] in K and K[r[3]][0] == "markov_rows_batch")
    for j, (s, e, nm, c) in enumerate(copies):
        ga, gb = M[c][3], M[c][4]
        w[f"copy {j + 1}: host blocked"] += e - s
        w[f"copy {j + 1}: of which GPU not yet at the copy"] += max(0, ga - s)
        w[f"copy {j + 1}: of which copy start -> host return"] += e - max(s, ga)
        w[f"copy {j + 1}: bytes"] += M[c][1]
    for j in range(len(copies) - 1):
        w[f"host between copy {j + 1} and copy {j + 2}"] += copies[j + 1][0] - copies[j][1]
    w["host before copy 1 (launch markov + confidence)"] += copies[0][0] - h0 if copies else 0
    tot.update(w)
    if dump == n:
        for s, e, nm, c in sel:
            g = ""
            if c in K:
                g = f"K {K[c][0]} d{K[c][1]} gpu[{(K[c][2] - h0) / 1e3:7.1f},{(K[c][3] - h0) / 1e3:7.1f}]"
            if c in M:
                g = f"M kind{M[c][0]} {M[c][1]}B d{M[c][2]} gpu[{(M[c][3] - h0) / 1e3:7.1f},{(M[c][4] - h0) / 1e3:7.1f}]"
            print(f"{(s - h0) / 1e3:7.1f} {(e - s) / 1e3:7.1f} {nm:22} {g}")
print(f"select phases {n}")
for k, v in tot.items():
    unit = "" if k.startswith(("copies", "draw rows")) or k.endswith("bytes") else " us"
    val = v / n if unit == "" else v / n / 1e3
    print(f"  {k:66} {val:8.2f}{unit}")
for k, label in (("sel", "device select span"), ("tail", "forward GPU tail at the markov_parts launch")):
    v = sorted(hist[k])
    q = lambda p: v[min(len(v) - 1, int(p * len(v)))] / 1e3
    print(f"  {label}: p10 {q(0.1):.1f}, median {q(0.5):.1f}, p90 {q(0.9):.1f} us")
