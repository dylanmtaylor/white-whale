#!/usr/bin/env python3
"""usage: nsys_launch_ledger.py <sqlite> [--layers]

Host-side launch ledger of a WW_NVTX=1 decode capture (light trace, `nsys launch -t cuda,nvtx`):
per engine-thread phase, per step and per layer, the host wall time, the CUDA API calls issued
(kernel launches, stream waits, event records, async copies, blocking calls) and, when the capture
has a CUPTI kernel table, the GPU time of the kernels those launches issued (by device). Written
for docs/notes/c1-launch-removal-2026-12-08.md. Standard library only; opens the export read-only.

Phases (engine thread NVTX, same names as nsys_idle_ledger.py):
  attn       the `attention` range of a layer (includes `attn_q`)
  expand     attention end -> `moe` start (expand_prepare, Engram, prepare)
  moe_entry  `moe` start -> `res_wait` start (router, top-k, shared expert, staging)
  res_wait   route read-back wait (host blocked on the router event)
  res_acquire / res_launch / res_finish
  moe_post   rest of `moe` after res_finish
  between    `moe` end -> next layer's `attention` start
  tail       layer 39's `moe` end -> next step's layer 0 `attention` start (head, sampling,
             commit, drafter, scheduler, next step's embedding). Split into
             tail_head (to the drafter's first launch on device 1 after the last layer),
             drafter (drafter forward + select, the nsys_drafter.py window) and tail_pre (the
             next target pass's prologue: from the drafter's last read-back to layer 0).
             The drafter split needs the kernel table; without it `tail` is reported whole.
Steps: consecutive layer-0 `attention` ranges (a step has 40 of them). Partial steps at the
capture edges are dropped. The ratio column is host wall / GPU kernel time of the work issued in
that phase (same device sum); > 1 means the phase issues slower than its own kernels run, so it
starves the GPU whenever the host has no lead.
"""
import bisect, collections, re, sqlite3, sys

argv = sys.argv[1:]
LAYERS = "--layers" in argv
argv = [a for a in argv if a != "--layers"]
if not argv:
    sys.exit(__doc__)
db = sqlite3.connect(f"file:{argv[0]}?mode=ro", uri=True)
names = dict(db.execute("select id,value from StringIds"))
tables = {r[0] for r in db.execute("select name from sqlite_master where type='table'")}
HAVE_K = "CUPTI_ACTIVITY_KIND_KERNEL" in tables

api = {}
for s, e, n, c, g in db.execute("select start,end,nameId,correlationId,globalTid from CUPTI_ACTIVITY_KIND_RUNTIME"):
    if c not in api or e - s > api[c][1] - api[c][0]:
        api[c] = (s, e, re.sub(r"_v\d+$", "", names[n]), g)
MAIN = collections.Counter(v[3] for v in api.values()).most_common(1)[0][0]
calls = sorted((s, e, n, c) for c, (s, e, n, g) in api.items() if g == MAIN)
call_s = [x[0] for x in calls]

K = {}
if HAVE_K:
    for c, sn, d, a, b in db.execute("select correlationId,shortName,deviceId,start,end from CUPTI_ACTIVITY_KIND_KERNEL"):
        K[c] = (names[sn], d, a, b)

nv = sorted((s, e, t) for s, e, t, g in db.execute(
    "select start,end,coalesce(text,(select value from StringIds where id=textId)),globalTid "
    "from NVTX_EVENTS where end is not null and eventType=59") if g == MAIN)
att = [(s, e) for s, e, t in nv if t == "attention"]
moe = [(s, e) for s, e, t in nv if t == "moe"]
sub = {k: [(s, e) for s, e, t in nv if t == k] for k in ("res_wait", "res_acquire", "res_launch", "res_finish")}
moe_s = [m[0] for m in moe]

# index sub-ranges by start for fast lookup
subs = {k: (v, [x[0] for x in v]) for k, v in sub.items()}
def sub_in(k, a, b):
    v, vs = subs[k]
    i = bisect.bisect_left(vs, a)
    if i < len(v) and v[i][0] < b:
        return v[i]
    return None

# group attention ranges into layers: the target pass has 40 attention ranges per step; drafter
# MTP stages have no `attention` NVTX range (they run inside the tail).
# a step starts at an attention range whose previous `moe` contains drafter-only ranges or at a gap
# > 3x the median inter-layer spacing; simplest robust rule: cut into runs of 40 by large gaps.
gaps = [att[i + 1][0] - att[i][0] for i in range(len(att) - 1)]
med = sorted(gaps)[len(gaps) // 2] if gaps else 0
runs, cur = [], [0]
for i, g in enumerate(gaps):
    if g > 3 * med and len(cur) == 40:
        runs.append(cur); cur = [i + 1]
    elif g > 3 * med:
        cur = [i + 1]
    else:
        cur.append(i + 1)
runs = [r for r in runs if len(r) == 40]
# keep only runs followed by another full run start (so the tail is complete)
steps = []
for k in range(len(runs) - 1):
    if runs[k + 1][0] == runs[k][-1] + 1:
        steps.append((runs[k], runs[k + 1][0]))
N = len(steps)
if not N:
    sys.exit("no full steps found")

APIK = {"cudaLaunchKernel": "launch", "cudaLaunchKernelExC": "launch", "cudaStreamWaitEvent": "wait",
        "cudaEventRecord": "record", "cudaMemcpyAsync": "acopy", "cudaMemcpyPeerAsync": "acopy",
        "cudaMemsetAsync": "acopy", "cudaEventSynchronize": "sync", "cudaMemcpy": "sync",
        "cudaStreamSynchronize": "sync", "cudaEventQuery": "query", "cudaSetDevice": "dev",
        "cudaGetDevice": "dev", "cudaMemGetInfo": "alloc", "cudaMalloc": "alloc", "cudaFree": "alloc",
        "cudaGraphLaunch": "launch"}
COLS = ("launch", "wait", "record", "acopy", "sync", "query", "alloc", "dev")

class Acc:
    __slots__ = ("wall", "n", "api", "apit", "launch_t", "sync_t", "gpu", "occ")
    def __init__(self):
        self.wall = 0; self.n = collections.Counter(); self.apit = 0; self.launch_t = 0; self.sync_t = 0
        self.gpu = collections.Counter(); self.occ = 0

acc = collections.defaultdict(Acc)       # phase -> Acc (summed over steps and layers)
lay = collections.defaultdict(Acc)       # (layer, phase) -> Acc
waitd = collections.defaultdict(list)    # layer -> res_wait durations

def charge(key_phase, layer, a, b):
    if b <= a:
        return
    for A in (acc[key_phase], lay[(layer, key_phase)]):
        A.wall += b - a; A.occ += 1
    i = bisect.bisect_left(call_s, a)
    while i < len(calls) and calls[i][0] < b:
        s, e, nm, c = calls[i]
        k = APIK.get(nm)
        d = min(e, b) - s
        for A in (acc[key_phase], lay[(layer, key_phase)]):
            A.apit += d
            if k:
                A.n[k] += 1
            if k == "launch":
                A.launch_t += d
            if k == "sync":
                A.sync_t += d
            if c in K:
                A.gpu[K[c][1]] += K[c][3] - K[c][2]
        i += 1

def drafter_window(a, b):
    """(start, end) of the drafter window inside the tail [a, b): first gather_embed launched on a
    device other than the target's layer-0 device after a, to the last blocking cudaMemcpy before b."""
    if not HAVE_K:
        return None
    i = bisect.bisect_left(call_s, a)
    ds = None
    tdev = None
    while i < len(calls) and calls[i][0] < b:
        c = calls[i][3]
        if c in K and K[c][0] == "gather_embed":
            ds = calls[i][0]; break
        i += 1
    if ds is None:
        return None
    j = bisect.bisect_left(call_s, b) - 1
    de = None
    while j >= 0 and calls[j][0] > ds:
        if calls[j][2] == "cudaMemcpy":
            de = calls[j][1]; break
        j -= 1
    return (ds, de or ds)

for run, nxt in steps:
    for L, ai in enumerate(run):
        a_s, a_e = att[ai]
        charge("attn", L, a_s, a_e)
        mi = bisect.bisect_left(moe_s, a_e)
        if mi >= len(moe):
            continue
        m_s, m_e = moe[mi]
        charge("expand", L, a_e, m_s)
        rw = sub_in("res_wait", m_s, m_e)
        ra = sub_in("res_acquire", m_s, m_e)
        rl = sub_in("res_launch", m_s, m_e)
        rf = sub_in("res_finish", m_s, m_e)
        if rw:
            charge("moe_entry", L, m_s, rw[0]); charge("res_wait", L, rw[0], rw[1]); waitd[L].append(rw[1] - rw[0])
        t = rw[1] if rw else m_s
        for name, r in (("res_acquire", ra), ("res_launch", rl), ("res_finish", rf)):
            if r:
                if r[0] > t:
                    charge("moe_misc", L, t, r[0])
                charge(name, L, r[0], r[1]); t = r[1]
        charge("moe_post", L, t, m_e)
        nxt_s = att[run[L + 1]][0] if L + 1 < 40 else att[nxt][0]
        if L + 1 < 40:
            charge("between", L, m_e, nxt_s)
        else:
            w = drafter_window(m_e, nxt_s)
            if w:
                charge("tail_head", 40, m_e, w[0]); charge("drafter", 40, w[0], w[1]); charge("tail_pre", 40, w[1], nxt_s)
            else:
                charge("tail", 40, m_e, nxt_s)

step_ms = sum(att[nxt][0] - att[run[0]][0] for run, nxt in steps) / 1e6 / N
print(f"{argv[0]}: {N} full steps, host step {step_ms:.2f} ms (layer-0 attention to layer-0 attention); kernel table: {'yes' if HAVE_K else 'NO (host-only)'}")
ORDER = ("attn", "expand", "moe_entry", "res_wait", "moe_misc", "res_acquire", "res_launch", "res_finish",
         "moe_post", "between", "tail", "tail_head", "drafter", "tail_pre")
hdr = f"{'phase':12} {'wall ms':>8} {'API ms':>7} {'launch ms':>9} {'sync ms':>7} " + " ".join(f"{c:>7}" for c in COLS)
if HAVE_K:
    hdr += f" {'GPU d0':>7} {'GPU d1':>7} {'host/GPU':>8}"
print("\n== per step (ms per step; call counts per step)")
print(hdr)
tot = Acc()
for p in ORDER:
    if p not in acc:
        continue
    A = acc[p]
    row = f"{p:12} {A.wall/1e6/N:8.3f} {A.apit/1e6/N:7.3f} {A.launch_t/1e6/N:9.3f} {A.sync_t/1e6/N:7.3f} " + " ".join(f"{A.n[c]/N:7.1f}" for c in COLS)
    if HAVE_K:
        g = A.gpu[0] + A.gpu[1]
        row += f" {A.gpu[0]/1e6/N:7.3f} {A.gpu[1]/1e6/N:7.3f} {((A.wall - A.sync_t)/g if g else 0):8.2f}"
    print(row)
    tot.wall += A.wall; tot.apit += A.apit; tot.launch_t += A.launch_t; tot.sync_t += A.sync_t
    tot.n.update(A.n); tot.gpu.update(A.gpu)
row = f"{'TOTAL':12} {tot.wall/1e6/N:8.3f} {tot.apit/1e6/N:7.3f} {tot.launch_t/1e6/N:9.3f} {tot.sync_t/1e6/N:7.3f} " + " ".join(f"{tot.n[c]/N:7.1f}" for c in COLS)
if HAVE_K:
    row += f" {tot.gpu[0]/1e6/N:7.3f} {tot.gpu[1]/1e6/N:7.3f}"
print(row)
print("   host/GPU = (wall - blocking syncs) / GPU kernel time of the work issued in the phase")

print("\n== per layer, mean over steps: host wall us (launches) by phase; res_wait = host blocked on the routes")
LP = ("attn", "expand", "moe_entry", "res_wait", "res_acquire", "res_launch", "res_finish", "moe_post", "between")
print(f"{'L':>3} " + " ".join(f"{p[:11]:>14}" for p in LP) + f" {'issue us':>9} {'launch/L':>8}")
agg = collections.defaultdict(list)
for L in range(40):
    cells = []
    issue = 0; nl = 0
    for p in LP:
        A = lay.get((L, p))
        if not A:
            cells.append(f"{'-':>14}"); continue
        cells.append(f"{A.wall/1e3/N:8.1f}({A.n['launch']/N:4.0f})")
        if p != "res_wait":
            issue += A.wall / 1e3 / N
        nl += A.n["launch"] / N
    agg["issue"].append(issue); agg["launch"].append(nl)
    if LAYERS or L in (0, 1, 2, 3, 8, 13, 14, 19, 20, 21, 24, 39):
        print(f"{L:3d} " + " ".join(cells) + f" {issue:9.1f} {nl:8.1f}")
print(f"mean issue us per layer {sum(agg['issue'])/40:.1f}, launches per layer {sum(agg['launch'])/40:.1f}")
print("\n== res_wait (host blocked on routes) per layer: mean us, share of layers < 10 us (host had no lead)")
line = []
for L in range(40):
    v = waitd[L]
    if v:
        line.append(f"{L}:{sum(v)/len(v)/1e3:.0f}/{sum(1 for x in v if x < 10_000)/len(v):.2f}")
print("  " + "  ".join(line))
allw = [x for v in waitd.values() for x in v]
print(f"  all layers: mean {sum(allw)/len(allw)/1e3:.1f} us, < 10 us in {sum(1 for x in allw if x < 10_000)/len(allw):.2%} of layer-steps, "
      f"< 30 us in {sum(1 for x in allw if x < 30_000)/len(allw):.2%}")
