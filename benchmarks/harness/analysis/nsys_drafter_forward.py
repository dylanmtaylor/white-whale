#!/usr/bin/env python3
"""usage: nsys_drafter_forward.py <sqlite> [--seq] [--rows N]
Per-kernel breakdown of the learned drafter's forward (DSpark: noise embedding, three MTP stages,
vocabulary head) on the device clock, from an nsys capture taken with WW_NVTX=1 (CUDA + NVTX).
The window is the one of nsys_drafter.py: the drafter's `gather_embed` (device 1) up to the first
`markov_parts` launch; here it is measured on the device clock, from the start of the drafter's
`gather_embed` to the start of the first `markov_parts` kernel.
Reported, per window (means over the windows whose kernel sequence has the modal length):
  - the device span, busy and idle time per device;
  - every kernel and copy of the modal sequence in device-start order: device, grid x block,
    mean and p50 GPU us, and the idle gap on its device before it (the critical-path view);
  - kernels grouped by (name, device, grid), with launches per window;
  - every kernel and copy of all windows mapped to the drafter's operations (projection by its
    mx_project grid, `prepare` with the projection it feeds, `mx_sum` with the one it sums), GPU us
    per window and device: what is weight-read-bound, what is attention, what is a hop;
  - the hop cost of the split projections (wq_b, wo_b, head) on device 1;
  - the router read-back timeline per MTP stage (what the shared expert hides today).
Written for the drafter dense-split study (docs/notes/planning-gap-round2-2026-12-13.md section 11)."""
import collections, sqlite3, statistics, sys

args = sys.argv[1:]
path = args[0]
show_seq = "--seq" in args
db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
names = dict(db.execute("select id,value from StringIds"))
rt = db.execute("select start,end,nameId,globalTid,correlationId from CUPTI_ACTIVITY_KIND_RUNTIME order by start").fetchall()
main = collections.Counter(r[3] for r in rt).most_common(1)[0][0]
K = {}
for c, s, d, a, b, gx, gy, gz, bx, by, bz, st in db.execute(
        "select correlationId,shortName,deviceId,start,end,gridX,gridY,gridZ,blockX,blockY,blockZ,streamId "
        "from CUPTI_ACTIVITY_KIND_KERNEL"):
    K[c] = (names[s], d, a, b, f"{gx}x{gy}x{gz}/{bx}", st)
M = {c: (k, n, d, a, b, st) for c, k, n, d, a, b, st in db.execute(
    "select correlationId,copyKind,bytes,deviceId,start,end,streamId from CUPTI_ACTIVITY_KIND_MEMCPY")}
best = {}
for i, r in enumerate(rt):
    key = r[4] if r[4] else ("nocorr", i)
    if r[3] == main and (key not in best or r[1] - r[0] > best[key][1] - best[key][0]):
        best[key] = r
ev = sorted((s, e, names[n].split("_v")[0], c) for s, e, n, g, c in best.values())

ge = [(i, K[c][1]) for i, (s, e, n, c) in enumerate(ev) if c in K and K[c][0] == "gather_embed"]
wins = []
for x, (i, d) in enumerate(ge):
    if d != 1 or x + 1 >= len(ge) or ge[x + 1][1] != 0:
        continue
    seg = ev[i:ge[x + 1][0]]
    fm = next((k for k, r in enumerate(seg) if r[3] in K and K[r[3]][0] == "markov_parts"), None)
    if fm is None:
        continue
    acts = []
    for s, e, nm, c in seg[:fm + 1]:
        if c in K:
            n_, d, a, b, g, st = K[c]
            acts.append((a, b, d, n_, g, st))
        elif c in M:
            k, nb, d, a, b, st = M[c]
            acts.append((a, b, d, f"copy{k}:{nb}B", "-", st))
    if not acts:
        continue
    t0 = next(a for a, b, d, n_, g, st in acts if n_ == "gather_embed")
    t1 = next(a for a, b, d, n_, g, st in acts if n_ == "markov_parts")
    body = sorted(x for x in acts if x[3] != "markov_parts" and x[0] >= t0 and x[0] < t1)
    # rows drafted: the grid x of the drafter's first `prepare_v2` (one block per row)
    rows = next((int(x[4].split("x")[0]) for x in body if x[3] == "prepare_v2"), None)
    api = {c: (s, e) for s, e, nm, c in seg}
    wins.append((t0, t1, body, rows, [(K[c][2], api[c][0], K[c][0], K[c][4]) for s, e, nm, c in seg if c in K]))

print(f"drafter forward windows: {len(wins)}; rows drafted histogram: {sorted(collections.Counter(w[3] for w in wins).items())}")
lens = collections.Counter(len(w[2]) for w in wins)
modal = lens.most_common(1)[0][0]
mw = [w for w in wins if len(w[2]) == modal]
sig = collections.Counter(tuple((x[2], x[3]) for x in w[2]) for w in mw)
top_sig, top_n = sig.most_common(1)[0]
mw = [w for w in mw if tuple((x[2], x[3]) for x in w[2]) == top_sig]
print(f"modal sequence: {modal} kernels/copies, {top_n} windows with an identical sequence")

def union(iv):
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out

span = statistics.mean(t1 - t0 for t0, t1, *_ in mw)
print(f"device span gather_embed -> markov_parts: mean {span / 1e3:.1f} us, "
      f"p50 {statistics.median(t1 - t0 for t0, t1, *_ in mw) / 1e3:.1f} us")
for d in (0, 1):
    b = statistics.mean(sum(e - s for s, e in union([(x[0], min(x[1], t1)) for x in body if x[2] == d]))
                        for t0, t1, body, *_ in mw)
    print(f"  device {d}: busy {b / 1e3:.1f} us, idle {(span - b) / 1e3:.1f} us")

# Per position (modal sequence)
pos = collections.defaultdict(list)
gap = collections.defaultdict(list)
for t0, t1, body, *_ in mw:
    last_end = {0: t0, 1: t0}
    for i, (a, b, d, n_, g, st) in enumerate(body):
        pos[i].append(b - a)
        gap[i].append(max(0, a - last_end[d]))
        last_end[d] = max(last_end[d], b)
if show_seq:
    print("sequence (device start order): idx dev name grid/block stream | mean us  p50 us | idle before on dev us")
    cum = 0.0
    for i, (a, b, d, n_, g, st) in enumerate(mw[0][2]):
        m = statistics.mean(pos[i]); cum += m if d == 1 else 0
        print(f"  {i:3} d{d} {n_:28} {g:22} s{st:<3} | {m / 1e3:7.1f} {statistics.median(pos[i]) / 1e3:7.1f} | {statistics.mean(gap[i]) / 1e3:6.1f}")

grp = collections.Counter(); grpn = collections.Counter()
for t0, t1, body, *_ in mw:
    for a, b, d, n_, g, st in body:
        grp[(n_, d, g)] += b - a; grpn[(n_, d, g)] += 1
nw = len(mw)
print("grouped (name, device, grid/block): GPU us per window, launches per window")
for k, v in grp.most_common():
    print(f"  d{k[1]} {k[0]:28} {k[2]:22} {v / nw / 1e3:8.1f} {grpn[k] / nw:5.1f}")
tot = collections.Counter()
for (n_, d, g), v in grp.items():
    tot[d] += v
print("sum of GPU time per device (us): " + ", ".join(f"d{d} {v / nw / 1e3:.1f}" for d, v in sorted(tot.items())))

# ---- operations ---------------------------------------------------------------------------
PROJ = {"20x2x26": "wq_a", "256x2x1": "wq_b (split)", "8x2x64": "wkv", "128x2x4": "wo_a (8 groups)",
        "40x2x7": "wo_b (split)", "36x2x15": "shared w1, w3", "80x2x7": "shared w2", "1010x1x1": "head (split)"}
ROUTED = {"write_descriptors", "rotate_input", "project", "prepare_down", "rotate_output", "finish"}
HOP = {"hop_push_kernel", "hop_poll_kernel", "hop_signal_kernel", "hop_interleave_split", "interleave"}


def classify(body):
    """(category, device, ns) per kernel/copy of one window."""
    out = []
    by_dev = collections.defaultdict(list)
    for x in body:
        by_dev[x[2]].append(x)
    for d, v in by_dev.items():
        for i, (a, b, dd, n_, g, st) in enumerate(v):
            grid = g.split("/")[0]
            if n_ == "mx_project":
                c = PROJ.get(grid, f"mx_project {grid}")
            elif n_ == "prepare" and grid != "9x1x1":
                nxt = next((y for y in v[i + 1:] if y[3] in ("mx_project", "stable_dot")), None)
                c = PROJ.get(nxt[4].split("/")[0], "other") if nxt and nxt[3] == "mx_project" else "other"
            elif n_ == "mx_sum":
                prv = next((y for y in reversed(v[:i]) if y[3] in ("mx_project", "stable_dot")), None)
                if prv and prv[3] == "mx_project":
                    c = PROJ.get(prv[4].split("/")[0], "other")
                elif prv and prv[4].startswith("16x5x3"):
                    c = "router"
                else:
                    c = "hyper-connection"
            elif n_ == "stable_dot":
                c = "router" if grid == "16x5x3" else "hyper-connection"
            elif n_ in ("prepare_v2", "expand") or (n_ == "prepare" and grid == "9x1x1"):
                c = "hyper-connection"
            elif n_ in ("normalize_rows", "transform_heads"):
                c = "attention norms, RoPE"
            elif n_ == "attend":
                c = "attention core"
            elif n_ in ROUTED:
                c = "routed experts"
            elif n_ == "shared_swiglu":
                c = "shared w1, w3"
            elif n_ in HOP or n_.startswith("copy10"):
                c = "hop, gather"
            elif n_.startswith("copy1:") and int(n_[6:-1]) >= (1 << 20):
                c = "expert uploads (H2D)"
            elif n_ == "gather_embed" or n_.startswith("copy1:"):
                c = "embedding"
            elif n_.startswith("copy2:"):
                c = "router"
            else:
                c = "other"
            out.append((c, d, b - a))
    return out


cat = collections.Counter(); catn = collections.Counter()
for t0, t1, body, *_ in wins:
    for c, d, ns in classify(body):
        cat[(c, d)] += ns; catn[(c, d)] += 1
W = len(wins)
names_c = sorted({c for c, _ in cat}, key=lambda c: -cat[(c, 1)] - cat[(c, 0)])
print(f"operations, all {W} windows (GPU us per window: device 1, device 0; launches per window d1 / d0):")
for c in names_c:
    print(f"  {c:24} d1 {cat[(c, 1)] / W / 1e3:7.1f}  d0 {cat[(c, 0)] / W / 1e3:7.1f}   "
          f"{catn[(c, 1)] / W:5.1f} / {catn[(c, 0)] / W:5.1f}")
print(f"  {'total':24} d1 {sum(v for (c, d), v in cat.items() if d == 1) / W / 1e3:7.1f}  "
      f"d0 {sum(v for (c, d), v in cat.items() if d == 0) / W / 1e3:7.1f}")
spans = [t1 - t0 for t0, t1, *_ in wins]
busy1 = statistics.mean(sum(e - s for s, e in union([(x[0], min(x[1], t1)) for x in body if x[2] == 1]))
                        for t0, t1, body, *_ in wins)
print(f"device span, all windows: mean {statistics.mean(spans) / 1e3:.1f} us; device 1 busy {busy1 / 1e3:.1f} us")

# ---- the split projections' cost on device 1 ------------------------------------------------
# A split block on device 1, from the push that feeds the peer (or the projection, for the head) to
# the end of the interleave that lands the peer's half: GPU time of its parts and the idle between.
print("split projections on device 1 (us per call, all windows): half GEMV | push | poll | merge | idle in block")
for label, grid, push_blocks in (("wq_b", "256x2x1", "12x1x1"), ("wo_b", "40x2x7", "64x1x1"), ("head", "1010x1x1", None)):
    acc = collections.defaultdict(list)
    for t0, t1, body, *_ in wins:
        v = [x for x in body if x[2] == 1]
        for i, x in enumerate(v):
            if x[3] != "mx_project" or not x[4].startswith(grid):
                continue
            j0 = i
            if push_blocks:
                j0 = max(k for k in range(i) if v[k][3] == "hop_push_kernel" and v[k][4].startswith(push_blocks))
            j1 = next((k for k in range(i, len(v)) if v[k][3] in ("hop_interleave_split", "interleave")), len(v) - 1)
            blk = v[j0:j1 + 1]
            acc["gemv"].append(x[1] - x[0])
            acc["push"].append(sum(y[1] - y[0] for y in blk if y[3] == "hop_push_kernel"))
            acc["poll"].append(sum(y[1] - y[0] for y in blk if y[3] == "hop_poll_kernel"))
            acc["merge"].append(sum(y[1] - y[0] for y in blk if y[3] in ("hop_interleave_split", "interleave")))
            busy_blk = sum(e - s for s, e in union([(y[0], y[1]) for y in blk]))
            acc["idle"].append((blk[-1][1] - blk[0][0]) - busy_blk)
            acc["span"].append(blk[-1][1] - blk[0][0])
    m = {k: statistics.mean(v) / 1e3 for k, v in acc.items()}
    print(f"  {label:5} {m['gemv']:6.1f} | {m['push']:5.1f} | {m['poll']:5.1f} | {m['merge']:5.1f} | {m['idle']:5.1f}"
          f"   block span {m['span']:6.1f} ({len(acc['gemv']) / W:.0f} per window)")

# ---- router read-back: what the shared expert hides -------------------------------------------
# Per MTP stage: the router's sum ends, its route read-back (D2H) ends, the host launches the first
# routed kernel (write_descriptors), it starts; the shared expert's GPU time in between.
print("router read-back per MTP stage (us after the router sum ends; all windows):")
acc = collections.defaultdict(list)
for t0, t1, body, rows, launches in wins:
    v = [x for x in body if x[2] == 1]
    wd = {l[0]: l[1] for l in launches if l[2] == "write_descriptors"}
    for i, x in enumerate(v):
        if not (x[3] == "stable_dot" and x[4].startswith("16x5x3")):
            continue
        r_end = next(y[1] for y in v[i + 1:] if y[3] == "mx_sum")
        cp = next((y for y in v[i + 1:] if y[3].startswith("copy2:")), None)
        w = next((y for y in v[i + 1:] if y[3] == "write_descriptors"), None)
        if cp is None or w is None:
            continue
        sh = [y for y in v[i + 1:] if y[0] < w[0] and y[3] in ("mx_project", "mx_sum", "prepare", "shared_swiglu")]
        api_wd = wd.get(w[0])
        acc["copy end"].append(cp[1] - r_end)
        if api_wd:
            acc["routed launch (host)"].append(api_wd - r_end)
        acc["routed start (GPU)"].append(w[0] - r_end)
        acc["shared expert GPU"].append(sum(y[1] - y[0] for y in sh))
        acc["shared end"].append(max(y[1] for y in sh) - r_end if sh else 0)
for k, v in acc.items():
    v = sorted(v)
    print(f"  {k:22} mean {statistics.mean(v) / 1e3:6.1f}  p10 {v[len(v) // 10] / 1e3:6.1f}  "
          f"p90 {v[len(v) * 9 // 10] / 1e3:6.1f}")
