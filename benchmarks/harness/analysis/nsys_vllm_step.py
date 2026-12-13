#!/usr/bin/env python3
"""usage: nsys_vllm_step.py <sqlite> [STEP_KERNEL=<regex>] [MIN_GRAPH_KERNELS=200] [SKIP=2]

Per-step decomposition of a decode capture that replays CUDA graphs (vLLM's FULL_DECODE_ONLY decode, traced with
`--cuda-graph-trace=node`, benchmarks/harness/nsys-vllm.yml), for the per-component comparison of the planning-gap
round 2 (docs/notes/planning-gap-round2-2026-12-13.md, plans/planning-gap-round2.md step 1). Standard library only;
opens the export read-only. Also runs on a White Whale capture (no graphs) with STEP_KERNEL=gather_embed.

STEPS
  Graph captures: a "target replay" is a cudaGraphLaunch whose kernels (same correlation id) number at least
  MIN_GRAPH_KERNELS on one device. A step on a device runs from the first kernel of one target replay to the first
  kernel of the next. Other replays (drafter graphs, small graphs) and eager kernels in between belong to the step.
  STEP_KERNEL=<regex>: steps start at each kernel matching it instead (per device), for captures without graphs.
  The first and last SKIP steps per device are dropped (capture edges).

OUTPUT (means per step, per device)
  - step interval, kernels per step (in target replays / other replays / eager), runtime API calls per step on the
    threads that launch on that device (launches, graph launches, blocking syncs and their time)
  - busy, both devices busy, one alone, neither (kernel time only, spinning waits matching SPIN_KERNEL excluded:
    default hop_poll_kernel; set SPIN_KERNEL to vLLM's custom all-reduce kernel if its trace shows long waits there;
    copies listed separately)
  - kernel families (regex table FAMILIES below; first match wins): GPU ms per step and kernels per step
  - copies per step by kind and size class
  - the largest idle gaps inside steps by (previous kernel -> next kernel), total ms per step: where the GPU waits
    (CPU experts, host round trips, cross-device all-reduce waits)
"""
import bisect, collections, re, sqlite3, sys

argv = sys.argv[1:]
if not argv or argv[0].startswith("-"):
    sys.exit(__doc__)
PATH = argv[0]
OPT = dict(a.split("=", 1) for a in argv[1:] if "=" in a)
STEP_RE = re.compile(OPT["STEP_KERNEL"]) if "STEP_KERNEL" in OPT else None
MIN_GK = int(OPT.get("MIN_GRAPH_KERNELS", 200))
SKIP = int(OPT.get("SKIP", 2))
SPIN_RE = re.compile(OPT.get("SPIN_KERNEL", r"^hop_poll_kernel$"))  # spinning waits: not "busy" in the overlap
FAMILIES = [
    ("all-reduce / collective", r"allreduce|all_reduce|AllReduce|nccl|cross_device|custom_ar|one_shot|two_shot|reduce_scatter|all_gather|hop_"),
    ("MoE: router / top-k", r"topk|top_k|route|gating|router|grouped_topk"),
    ("MoE: experts (fused / EXL3)", r"moe|expert|exl3|marlin|fused_moe|^project$|prepare_down|rotate_input|rotate_output|swiglu"),
    ("attention / indexer / MLA", r"flash|mla|attn|attention|sparse|indexer|mqa|paged|fast_|kv_|qkv|window"),
    ("dense GEMM / GEMV", r"gemm|gemv|cutlass|cublas|nvjet|matmul|sm\d+_xmma|mx_project|mx_sum|stable_dot|fp8_|scaled_mm|dot|^prepare$"),
    ("norm / residual / hyper-connections", r"norm|rms|residual|hc_|mix|expand|layernorm|add_"),
    ("sampling / speculative verify", r"sample|sampl|reject|argmax|gumbel|spec_verify|split_|score_rows|finish_split|softmax|logit"),
    ("drafter (DSpark / MTP / Markov)", r"dspark|markov|mtp|draft|confidence"),
    ("elementwise / copy / misc", r"elementwise|vectorized|copy|cat|fill|index|gather|scatter|triton|unrolled|reduce"),
]
FAM = [(n, re.compile(r, re.I)) for n, r in FAMILIES]
def family(name):
    for n, r in FAM:
        if r.search(name):
            return n
    return "other"

db = sqlite3.connect(f"file:{PATH}?mode=ro", uri=True)
names = dict(db.execute("select id,value from StringIds"))
cols = {r[1] for r in db.execute("pragma table_info(CUPTI_ACTIVITY_KIND_KERNEL)")}
gcol = "graphId" if "graphId" in cols else "NULL"
K = db.execute(f"select start,end,deviceId,correlationId,shortName,{gcol} from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
devs = sorted({k[2] for k in K})
api = {}
for s, e, n, c, g in db.execute("select start,end,nameId,correlationId,globalTid from CUPTI_ACTIVITY_KIND_RUNTIME"):
    api[c] = (s, e, re.sub(r"_v\d+$", "", names[n]), g)

# which threads launch on which device (by the kernels they launched)
thr_dev = collections.Counter()
for s, e, d, c, n, g in K:
    if c in api:
        thr_dev[(api[c][3], d)] += 1
dev_threads = collections.defaultdict(set)
for (t, d), n in thr_dev.items():
    dev_threads[d].add(t)

# step starts per device
starts = {}
kind = {}
for d in devs:
    kd = [k for k in K if k[2] == d]
    if STEP_RE is not None:
        starts[d] = [k[0] for k in kd if STEP_RE.search(names[k[4]])]
        for k in kd:
            kind[(k[3], k[0])] = "eager"
        continue
    per_corr = collections.Counter(k[3] for k in kd if k[5] is not None)
    target = {c for c, n in per_corr.items() if n >= MIN_GK}
    first = {}
    for k in kd:
        if k[3] in target and k[3] not in first:
            first[k[3]] = k[0]
        kind[(k[3], k[0])] = "target" if k[3] in target else ("graph" if k[5] is not None else "eager")
    starts[d] = sorted(first.values())

def steps_of(d):
    v = starts[d]
    pairs = list(zip(v, v[1:]))
    return pairs[SKIP:len(pairs) - SKIP] if len(pairs) > 2 * SKIP else pairs

def union(iv):
    iv.sort(); out = []
    for s, e in iv:
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out
def total(u):
    return sum(e - s for s, e in u)
def inter(a, b):
    i = j = 0; t = 0
    while i < len(a) and j < len(b):
        s = max(a[i][0], b[j][0]); e = min(a[i][1], b[j][1])
        if e > s: t += e - s
        if a[i][1] < b[j][1]: i += 1
        else: j += 1
    return t

print(f"{PATH}: devices {devs}; step definition: {'kernel ' + STEP_RE.pattern if STEP_RE else f'graph replays with >= {MIN_GK} kernels'}")
M = db.execute("select start,end,deviceId,copyKind,bytes from CUPTI_ACTIVITY_KIND_MEMCPY order by start").fetchall()
CK = {1: "H2D", 2: "D2H", 8: "D2D", 10: "P2P"}
for d in devs:
    st = steps_of(d)
    if not st:
        print(f"device {d}: no steps found"); continue
    n = len(st); lo, hi = st[0][0], st[-1][1]
    kd = [k for k in K if k[2] == d and lo <= k[0] < hi]
    print(f"\n== device {d}: {n} steps, step interval {(hi - lo) / n / 1e6:.3f} ms")
    kc = collections.Counter(kind.get((k[3], k[0]), "eager") for k in kd)
    print("   kernels per step: " + ", ".join(f"{a} {b / n:.1f}" for a, b in kc.most_common()))
    calls = collections.defaultdict(lambda: [0, 0.0])
    for c, (s, e, nm, t) in api.items():
        if t in dev_threads[d] and lo <= s < hi:
            if nm.startswith(("cudaLaunchKernel", "cudaGraphLaunch", "cudaEventSynchronize", "cudaStreamSynchronize",
                              "cudaDeviceSynchronize", "cudaMemcpy", "cudaLaunchHostFunc", "cuLaunchKernel")):
                calls[nm][0] += 1; calls[nm][1] += (e - s) / 1e6
    for nm, (c, t) in sorted(calls.items(), key=lambda x: -x[1][1]):
        print(f"   api {nm:28s} {c / n:8.1f}/step {t / n:7.3f} ms/step")
    fam = collections.defaultdict(lambda: [0.0, 0])
    for k in kd:
        f = family(names[k[4]]); fam[f][0] += (k[1] - k[0]) / 1e6; fam[f][1] += 1
    print("   family                                      ms/step   kernels/step")
    for f, (t, c) in sorted(fam.items(), key=lambda x: -x[1][0]):
        print(f"   {f:42s} {t / n:8.3f} {c / n:10.1f}")
    top = collections.Counter(); topn = collections.Counter()
    for k in kd:
        top[names[k[4]]] += (k[1] - k[0]) / 1e6; topn[names[k[4]]] += 1
    print("   top kernels (ms/step, n/step):")
    for nm, t in top.most_common(15):
        print(f"      {nm[:60]:60s} {t / n:7.3f} {topn[nm] / n:7.1f}")
    cp = collections.defaultdict(lambda: [0, 0.0])
    for s, e, dd, ck, b in M:
        if dd == d and lo <= s < hi:
            cls = "<64KB" if b < 65536 else ("<1MB" if b < 1 << 20 else ("<8MB" if b < 8 << 20 else ">=8MB"))
            cp[(CK.get(ck, str(ck)), cls)][0] += 1; cp[(CK.get(ck, str(ck)), cls)][1] += (e - s) / 1e6
    for (a, b), (c, t) in sorted(cp.items(), key=lambda x: -x[1][1]):
        print(f"   copies {a} {b:6s} {c / n:7.1f}/step {t / n:7.3f} ms/step")
    # idle gaps inside steps (kernel-to-kernel on this device)
    ks = sorted(kd)
    gaps = collections.defaultdict(lambda: [0, 0.0])
    end_max = None; prev = None
    for k in ks:
        if end_max is not None and k[0] > end_max:
            g = (k[0] - end_max) / 1e6
            if g >= 0.005:
                gaps[(names[prev[4]][:28], names[k[4]][:28])][0] += 1
                gaps[(names[prev[4]][:28], names[k[4]][:28])][1] += g
        if end_max is None or k[1] > end_max:
            end_max = k[1]; prev = k
    idle = sum(v[1] for v in gaps.values())
    print(f"   idle gaps >= 5 us inside the window: {idle / n:.3f} ms/step; largest by (previous -> next kernel):")
    for (a, b), (c, t) in sorted(gaps.items(), key=lambda x: -x[1][1])[:12]:
        print(f"      {a:28s} -> {b:28s} {t / n:7.3f} ms/step {c / n:5.1f}/step")

# both / one / neither over the common window of the first two devices
if len(devs) >= 2 and all(steps_of(d) for d in devs[:2]):
    a, b = devs[:2]
    lo = max(steps_of(a)[0][0], steps_of(b)[0][0]); hi = min(steps_of(a)[-1][1], steps_of(b)[-1][1])
    n = sum(1 for s, e in steps_of(a) if s >= lo and e <= hi) or 1
    ua = union([[max(k[0], lo), min(k[1], hi)] for k in K
                if k[2] == a and k[1] > lo and k[0] < hi and not SPIN_RE.search(names[k[4]])])
    ub = union([[max(k[0], lo), min(k[1], hi)] for k in K
                if k[2] == b and k[1] > lo and k[0] < hi and not SPIN_RE.search(names[k[4]])])
    both = inter(ua, ub); ta, tb = total(ua), total(ub); w = hi - lo
    print(f"\n== overlap, devices {a} / {b}, {n} steps of device {a} in the common window ({w / 1e6 / n:.3f} ms/step)")
    print(f"   busy {ta / 1e6 / n:.3f} / {tb / 1e6 / n:.3f}; both {both / 1e6 / n:.3f}; {a} alone {(ta - both) / 1e6 / n:.3f}; "
          f"{b} alone {(tb - both) / 1e6 / n:.3f}; neither {(w - ta - tb + both) / 1e6 / n:.3f} ms/step")
