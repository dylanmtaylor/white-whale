#!/usr/bin/env python3
"""usage: nsys_host_replay.py <sqlite> [--scenario NAME ...] [PARAM=value ...]

Trace-driven host-time model for docs/notes/c1-launch-removal-2026-12-08.md (CPU go/no-go for launch
removal at C1). Replays a WW_NVTX=1 light capture (`nsys launch -t cuda,nvtx`, one engine thread)
with the engine thread's host timeline changed, and reports the resulting step time. Standard
library only; opens the export read-only.

MODEL
  Host:  the engine thread's CUDA API calls in their original order. Call i keeps its host-code gap
         to the previous call and its own duration, unless the scenario changes them. A blocking
         call (cudaEventSynchronize, synchronous cudaMemcpy, cudaStreamSynchronize) returns at
         max(start + its non-blocking cost, completion of what it waits for in the replayed
         schedule + WAKE).
  GPU:   kernels, copies and memsets keep their traced durations (kernels x GPU_SCALE in every
         scenario but `base`: the untraced calibration, see below). An op starts at
         max(its launch call's replayed end + LAUNCH_LAT, its stream's previous op end + B2B,
             every event it waits on + EVENT_LAT, legacy implicit predecessors + B2B).
         Streams: an op's stream is its CUPTI stream, except peer copies (CUPTI runs them on an
         internal stream), which take the stream of the next cudaEventRecord within 4 calls
         (nsys_idle_ledger.py's heuristic), else the device's NULL stream. Legacy implicit
         synchronization is modelled between each context's NULL stream (flag 3) and its blocking
         streams (flag 1) only; non-blocking streams (flag 2) have none.
         Events: a record captures the completion time of everything ordered before it on its
         stream (previous op and earlier waits), so wait -> record chains through op-less streams
         resolve exactly.
  Hop pollers (hop_poll_kernel): their span is elastic. Each poller is matched in the original
         trace to the push/signal kernel on the other device whose end is the latest one <= the
         poller's end + 1 us among those issued before it; in the replay it ends at
         max(start + POLL_MIN, producer end + its traced hop latency (clamped to 0.5-10 us)).
  Not modelled: SM contention between concurrent kernels, copy-engine contention, allocator
         calls' implicit synchronization (cudaFree/cudaMalloc keep their traced duration).

CALIBRATION
  `base` reproduces the traced step within ~1 % (GCC-c1: 20.20 against 20.40 ms). Removing CUPTI's
  per-call host overhead alone (`untraced`, GPU_SCALE=1) recovers only ~0.4 of the ~1.75 ms
  traced/untraced gap, so the trace also inflates kernel time: GPU_SCALE=0.93 makes `untraced`
  land on the untraced r77 C1 step (18.67 ms). Every other scenario is read against `untraced`
  with the same GPU_SCALE.

SCENARIOS (host changes; combinations are named by concatenation, e.g. ABTP = A+B+T+P)
  base         nothing changed: validates the model against the traced step
  untraced     every API call minus CUPTI's per-call overhead (DELTA_LAUNCH for launches,
               DELTA_OTHER for other calls; cuKernelGetName, the tracer's own query, to 0)
  free         untraced + every non-blocking call and host gap of the step = 0 (host infinitely
               fast; only blocking waits and their wake-ups remain): the launch-removal floor
  A            untraced + F9-style graphs: in every layer, the host calls of attention, expand
               and the MoE entry (everything from `attention` start to `res_wait`, blocking calls
               excepted) collapse into GRAPH_US per segment run (two runs per layer: head, tail);
               on the 12 indexer/compressor layers the eager body keeps its share of host time
               (launches beyond the 38 of a plain layer)
  A_all        as A, with the bodies captured too (stage A + per-width index buckets)
  B            untraced + an expert-pass graph: the host calls of res_acquire/res_launch/res_finish
               collapse into GRAPH_US (all layers; the C1 resident case without fills)
  AB           A + B
  T            untraced + the step tail's non-blocking host work (layer 39 `moe` end -> next layer
               0 `attention`; head, sampling, commit, drafter, scheduler, embedding) = 0
  D            untraced + only the drafter window's launches and host gaps = 0
  L0           untraced + layers 0 and 1 and the layer-19/20 hand-off only, as in A
  ABT          A + B + T
  P            untraced + programmatic dependent launch: every same-stream kernel->kernel gap
               into a kernel matching PDL_SET (default: every kernel) is B2B_PDL (default 0)
  E            untraced + launch overhead cut by DELTA_E per launch (cheaper launches:
               cudaLaunchKernelEx/argument buffers/no per-launch device lookups)
  S            untraced + the synchronous in-layer copies made asynchronous (Engram unpack H2D on
               layers 0/13, the layer-19 hand-off D2H; the other device's NULL stream waits for it)
  R            untraced + the per-layer route read-back wait removed (host never blocks in
               res_wait; GPU work unchanged: the value of a sync-free resident MoE at zero GPU cost).
               R_EXPERT_US (default 0) is added to the GPU time of every expert-projection kernel
               (`project*`) launched inside the 40 target layers: the device-side cost of a resident
               dispatch (WW_RESIDENT_DISPATCH: upper-bound grids whose padded jobs exit at once;
               docs/notes/resident-dispatch-2026-12-13.md), swept by the caller
  C            untraced + FUSE-to-1 kernel fusion everywhere: launch cost and same-stream
               kernel->kernel gaps / FUSE (GPU work unchanged: an upper bound for fusion)
  X            untraced + every expert fetch copy (H2D or P2P, >= 8 MiB) takes zero time (the value of a
               miss-free decode step: a perfect hot set or misses computed elsewhere)
  G            untraced + targeted fusion groups (docs/notes/planning-gap-round2-2026-12-13.md):
               maximal runs of same-stream kernels whose adjacent pairs are in FUSE_GROUPS (comma list
               of group names below) become one launch. Every member but the first loses its launch
               call and the host-code gap before it; its GPU work stays and starts back to back
               (gap 0) after its predecessor. A pair is not joined across an event wait on that
               stream. FUSE_SUM_US is added to the GPU time of every joined mx_project -> mx_sum
               pair (the serial last-CTA split sum of a fused GEMV). Groups:
                 dense   prepare -> mx_project -> mx_sum (WW_FUSED_GEMV)
                 prep    prepare -> mx_project only (the B operand rounded on the fly; mx_sum kept)
                 dot     stable_dot -> mx_sum (the dots' split sum)
                 hop     hop_poll -> hop_interleave_split | prepare | scatter_peer, mx_sum |
                         normalize_rows_v2 | rotate_output -> hop_push / hop_signal
                 entry   mx_sum -> route_topk_kernel | mix_update | normalize_rows_v2 | qkv_prep
                 markov  markov_parts / finish_parts chains (one launch per drafter chain)
                 expert  rotate_input -> project -> prepare_down -> project -> rotate_output,
                         scatter_peer -> finish (model only: a fused expert pass)
                 attn    qkv_prep -> fast_* -> window_out_rot (model only: a fused attention core)
               The groups as built (WW_DECODE_FUSE, planning-gap round-2 note section 8; `prep` above is
               built as modelled):
                 hopb    hop_poll -> hop_interleave_split | prepare | mx_project | scatter_peer, and
                         mx_sum -> hop_signal (the pushes stay separate launches)
                 entryb  mx_sum -> route_topk_kernel | mix_update | normalize_rows_v2 (not qkv_prep)
               Combine with P as PG (PDL on the surviving launches).
  W            untraced + a drafter what-if on the GPU side (docs/notes/planning-gap-round2-2026-12-13.md
               section 11): every kernel launched inside the drafter window on device DW_DEV whose
               "name gridXxgridYxgridZ" matches the regex DW_RE takes DW_SCALE x its (scaled) GPU time
               plus DW_ADD_US (e.g. a projection split over both cards: DW_SCALE=0.5 and the measured
               split overhead in DW_ADD_US). Host calls unchanged. Read against `untraced`.

PARAMETERS (us unless noted): LAUNCH_LAT, B2B, EVENT_LAT, WAKE, POLL_MIN, DELTA_LAUNCH, DELTA_OTHER,
  GRAPH_US, B2B_PDL, PDL_SET (regex), DELTA_E, FUSE, GPU_SCALE (factor), FUSE_LAYERS (1: scenario G joins only
  pairs inside the 40 target layers), R_EXPERT_US (scenario R); see the constants below.
  Other scenario names: freeP, freeS, freeSR, freeSRP, A_allBT, AP, ABTP, SA, SP, SR, SABT, SABTP,
  SRABTP.

Times are reported per step: device-0 `gather_embed` start to the next one (same definition as
nsys_idle_ledger.py), mean over the full steps of the capture.
"""
import bisect, collections, re, sqlite3, sys

argv = sys.argv[1:]
if not argv or argv[0].startswith("-"):
    sys.exit(__doc__)
PATH = argv[0]
SCEN = []
i = 1
while i < len(argv):
    if argv[i] == "--scenario":
        SCEN.append(argv[i + 1]); i += 2
    else:
        i += 1
if not SCEN:
    SCEN = ["base", "untraced", "free", "freeP", "A", "A_all", "B", "AB", "T", "D", "L0", "ABT", "A_allBT", "P", "AP", "ABTP", "E", "C", "S", "SA", "SP", "SABT", "SABTP", "R", "SR", "SRABTP", "freeS", "freeSR", "freeSRP"]

# ------------------------------------------------------------------------------- constants (us)
LAUNCH_LAT = 1.0      # launch call end -> kernel start on an idle stream (calibrated below)
B2B = 0.3             # same-stream back-to-back gap (ledger: 0.2-0.4 us per issued pair)
EVENT_LAT = 1.0       # cross-stream event edge, same device
WAKE = 3.0            # host wake-up after a blocking call's completion
POLL_MIN = 1.5        # a poller that finds its flag already set
DELTA_LAUNCH = 0.7    # CUPTI overhead per cudaLaunchKernel (us), see --calibrate output
DELTA_OTHER = 0.3     # CUPTI overhead per other API call
GRAPH_US = 12.0       # host cost of one decode-graph replay (ds_dg_launch_peer: ~10 runtime calls)
B2B_PDL = 0.0
DELTA_E = 0.5
FUSE = 3.0            # scenario C: launches and same-stream transitions per kernel fused away (3 -> 1)
GPU_SCALE = 1.0      # kernel durations x this in every scenario but base (untraced calibration)
PDL_RE = None       # PDL_SET=<regex>: scenario P applies only to kernels whose name matches
FUSE_GROUPS = "dense,hop,entry,markov"  # scenario G: the groups joined (see SCENARIOS)
FUSE_SUM_US = 0.0     # scenario G: extra GPU us per joined mx_project -> mx_sum pair
FUSE_LAYERS = 0.0     # scenario G: 1 = join only pairs launched inside the 40 target layers (WW_DECODE_FUSE's
                      # armed window without the head; no drafter, sampling or step-tail launch)
X_CK = (1, 10)        # scenario X: copy kinds made free (X_CK=1: H2D only, X_CK=10: P2P only)
DW_RE = None          # scenario W: regex on "name gridXxgridYxgridZ" of drafter-window kernels
DW_DEV = 1.0          # scenario W: the device whose matching kernels change
DW_SCALE = 1.0        # scenario W: GPU time factor of a matching kernel
DW_ADD_US = 0.0       # scenario W: GPU us added to a matching kernel
R_EXPERT_US = 0.0     # scenario R: extra GPU us per expert-projection kernel in the target layers
for a in argv:
    if "=" in a and a.split("=")[0].isupper():
        k, v = a.split("=", 1)
        if k == "PDL_SET":
            PDL_RE = re.compile(v)
        elif k == "FUSE_GROUPS":
            FUSE_GROUPS = v
        elif k == "X_CK":
            X_CK = tuple(int(x) for x in v.split(","))
        elif k == "DW_RE":
            DW_RE = re.compile(v)
        else:
            globals()[k] = float(v)

db = sqlite3.connect(f"file:{PATH}?mode=ro", uri=True)
names = dict(db.execute("select id,value from StringIds"))
api = {}
for s, e, n, c, g in db.execute("select start,end,nameId,correlationId,globalTid from CUPTI_ACTIVITY_KIND_RUNTIME"):
    if c not in api or e - s > api[c][1] - api[c][0]:
        api[c] = (s, e, re.sub(r"_v\d+$", "", names[n]), g)
MAIN = collections.Counter(v[3] for v in api.values()).most_common(1)[0][0]
calls = sorted((s, e, n, c) for c, (s, e, n, g) in api.items() if g == MAIN)
call_s = [x[0] for x in calls]
NC = len(calls)

class Op:
    __slots__ = ("corr", "dev", "ps", "ls", "s", "e", "kind", "name", "bytes", "ck", "ns", "ne", "prod", "hop", "grid")
ops = {}
for s, e, d, st, n, c, gx, gy, gz in db.execute(
        "select start,end,deviceId,streamId,shortName,correlationId,gridX,gridY,gridZ from CUPTI_ACTIVITY_KIND_KERNEL"):
    o = Op(); o.corr, o.dev, o.ps, o.ls, o.s, o.e, o.kind, o.name, o.bytes, o.ck = c, d, st, st, s, e, "k", names[n], 0, 0
    o.prod = None; o.hop = 0; o.grid = f"{gx}x{gy}x{gz}"; ops[c] = o
for s, e, d, st, c, k, b in db.execute("select start,end,deviceId,streamId,correlationId,copyKind,bytes from CUPTI_ACTIVITY_KIND_MEMCPY"):
    o = Op(); o.corr, o.dev, o.ps, o.ls, o.s, o.e, o.kind, o.name, o.bytes, o.ck = c, d, st, st, s, e, "c", "copy", b, k
    o.prod = None; o.hop = 0; o.grid = ""; ops[c] = o
for s, e, d, st, c in db.execute("select start,end,deviceId,streamId,correlationId from CUPTI_ACTIVITY_KIND_MEMSET"):
    o = Op(); o.corr, o.dev, o.ps, o.ls, o.s, o.e, o.kind, o.name, o.bytes, o.ck = c, d, st, st, s, e, "m", "memset", 0, 0
    o.prod = None; o.hop = 0; o.grid = ""; ops[c] = o
null_stream = dict(db.execute("select deviceId,nullStreamId from TARGET_INFO_CUDA_CONTEXT_INFO"))
NULLS = set(null_stream.values())
flag = dict(db.execute("select streamId,flag from TARGET_INFO_CUDA_STREAM"))
records = {c: (st, ev) for st, c, ev in db.execute("select streamId,correlationId,eventId from CUPTI_ACTIVITY_KIND_CUDA_EVENT")}
waits = {}; evsync = {}; ssync = {}
for st, c, ev, ty in db.execute("select streamId,correlationId,eventId,syncType from CUPTI_ACTIVITY_KIND_SYNCHRONIZATION"):
    if ty == 2: waits[c] = (st, ev)
    elif ty == 1: evsync[c] = ev
    elif ty == 3: ssync[c] = st
dev_of_stream = {}
for o in ops.values():
    dev_of_stream.setdefault(o.ps, o.dev)
for d, st in null_stream.items():
    dev_of_stream[st] = d

# logical streams of copies on CUPTI-internal streams (peer copies)
engine_streams = {st for st, _ in records.values()} | {st for st, _ in waits.values()} | NULLS
corr_idx = {c: i for i, (s, e, n, c) in enumerate(calls)}
NEUTRAL = ("cudaGetDevice", "cudaSetDevice", "cuKernelGetName", "cudaGetLastError", "cudaPeekAtLastError")
for o in ops.values():
    if o.kind != "c" or o.ps in engine_streams or o.corr not in corr_idx:
        continue
    i = corr_idx[o.corr]; found = None; seen = 0
    for j in range(i + 1, min(i + 16, NC)):
        nm = calls[j][2]
        if nm in NEUTRAL:
            continue
        if nm == "cudaEventRecord" and calls[j][3] in records:
            found = records[calls[j][3]][0]; break
        seen += 1
        if nm.startswith(("cudaLaunch", "cudaMemcpy")) or seen > 3:
            break
    o.ls = found if found is not None else null_stream.get(o.dev, o.ps)
    dev_of_stream.setdefault(o.ls, o.dev)

# hop pollers: producer = latest push/signal on the other device ending <= poll end + 1 us, issued before
HOP_POLL = re.compile(r"hop_poll_kernel"); HOP_PUSH = re.compile(r"hop_push_kernel|hop_signal_kernel")
pushes = collections.defaultdict(list)
for o in ops.values():
    if o.kind == "k" and HOP_PUSH.search(o.name) and o.corr in api:
        pushes[o.dev].append((o.e, api[o.corr][0], o))
for d in pushes:
    pushes[d].sort(key=lambda x: x[0])
push_e = {d: [x[0] for x in v] for d, v in pushes.items()}
npoll = nmatched = 0
for o in ops.values():
    if o.kind == "k" and HOP_POLL.search(o.name) and o.corr in api:
        npoll += 1
        L = api[o.corr][0]
        best = None
        for d, v in pushes.items():
            if d == o.dev:
                continue
            j = bisect.bisect_right(push_e[d], o.e + 1000) - 1
            while j >= 0 and v[j][1] > L:  # must be issued before the poller
                j -= 1
            if j >= 0 and (best is None or v[j][0] > best.e):
                best = v[j][2]
        if best is not None and best.e > o.s:  # the poller was really waiting for it
            o.prod = best; o.hop = min(10000, max(500, o.e - best.e)); nmatched += 1

# ----------------------------------------------------------------------------- NVTX phase / layer
nv = sorted((s, e, t) for s, e, t, g in db.execute(
    "select start,end,coalesce(text,(select value from StringIds where id=textId)),globalTid "
    "from NVTX_EVENTS where end is not null and eventType=59") if g == MAIN)
att = [(s, e) for s, e, t in nv if t == "attention"]
att_s = [a[0] for a in att]
moe = [(s, e) for s, e, t in nv if t == "moe"]
moe_s = [m[0] for m in moe]
def ranges(name):
    v = [(s, e) for s, e, t in nv if t == name]
    return v, [x[0] for x in v]
RW = ranges("res_wait"); RA = ranges("res_acquire"); RL = ranges("res_launch"); RF = ranges("res_finish")
DRAFT = [(s, e) for s, e, t in nv if t in ("routes", "router_wait", "ep_groups", "ep_cold", "ep_hot")]
def inside(rs, t):
    v, vs = rs
    j = bisect.bisect_right(vs, t) - 1
    return j >= 0 and v[j][0] <= t < v[j][1]

# step boundaries on the host: target gather_embed launches on device 0
ge0 = sorted((o.s, o) for o in ops.values() if o.kind == "k" and o.name == "gather_embed" and o.dev == min(null_stream))
host_ge = sorted(api[o.corr][0] for _, o in ge0 if o.corr in api)
# layer index of a host instant: number of attention starts since the step's target gather_embed launch
def layer_of(t):
    j = bisect.bisect_right(host_ge, t) - 1
    if j < 0:
        return None
    lo = bisect.bisect_left(att_s, host_ge[j]); hi = bisect.bisect_right(att_s, t)
    n = hi - lo
    if n <= 0:
        return -1
    if n >= 40:
        k = bisect.bisect_right(moe_s, t) - 1
        if k >= 0 and moe[k][1] <= t and moe[k][0] >= att_s[hi - 1]:
            return 40
        return 39
    return n - 1
def in_target_layers(t):
    """Host instant t lies in one of the step's 40 target layers: after the step's first attention range
    starts and before the 40th layer's MoE range ends (a 41st attention range would be the drafter's)."""
    j = bisect.bisect_right(host_ge, t) - 1
    if j < 0:
        return False
    lo = bisect.bisect_left(att_s, host_ge[j]); hi = bisect.bisect_right(att_s, t)
    n = hi - lo
    if n < 1 or n > 40:
        return False
    if n == 40:
        k = bisect.bisect_right(moe_s, t) - 1
        if k >= 0 and moe[k][1] <= t and moe[k][0] >= att_s[hi - 1]:
            return False
    return True
# launches inside each attention range (to find indexer/compressor bodies)
att_launch = collections.Counter()
for s, e, n, c in calls:
    if n.startswith("cudaLaunchKernel"):
        j = bisect.bisect_right(att_s, s) - 1
        if j >= 0 and att[j][0] <= s < att[j][1]:
            att_launch[j] += 1
def phase_of(t):
    """(layer, phase) of host instant t: phases pre/attn/expand/moe_entry/res_wait/res/moe_other/tail."""
    L = layer_of(t)
    if L is None:
        return None, None
    if L == 40 or L == -1:
        return L, "tail"
    j = bisect.bisect_right(att_s, t) - 1
    if j >= 0 and att[j][0] <= t < att[j][1]:
        return L, "attn"
    k = bisect.bisect_right(moe_s, t) - 1
    in_moe = k >= 0 and moe[k][0] <= t < moe[k][1] and moe[k][0] >= att_s[j]
    if not in_moe:
        return L, "expand"
    if inside(RW, t):
        return L, "res_wait"
    if inside(RA, t) or inside(RL, t) or inside(RF, t):
        return L, "res"
    # between moe start and res_wait start -> entry; after res_wait end -> moe_other
    v, vs = RW
    r = bisect.bisect_right(vs, t)
    if r < len(v) and v[r][0] < moe[k][1]:
        return L, "moe_entry"
    return L, "moe_other"

BLOCKING = ("cudaEventSynchronize", "cudaStreamSynchronize", "cudaDeviceSynchronize")
call_info = []
sync_async = set()  # scenario S: Engram unpack H2D (layers 0/13) and the layer-19 hand-off D2H
for idx, (s, e, n, c) in enumerate(calls):
    L, ph = phase_of(s)
    j = bisect.bisect_right(att_s, s) - 1
    blocking = n in BLOCKING or (n == "cudaMemcpy")
    call_info.append((L, ph, j, blocking))
    mo = ops.get(c)
    if n == "cudaMemcpy" and mo is not None and L is not None and 0 <= L <= 39 and mo.kind == "c" and (
            (mo.ck == 1 and mo.bytes < (1 << 20)) or (mo.ck == 2 and L == 19)):
        sync_async.add(idx)
drafter_window = set()
# drafter window: from the drafter gather_embed launch (device != dev0 target) after layer 39 to the
# last synchronous cudaMemcpy before the next step's target gather_embed launch
gs = [api[o.corr][0] for o in ops.values() if o.kind == "k" and o.name == "gather_embed" and o.dev != min(null_stream) and o.corr in api]
gs.sort()
for k in range(len(host_ge) - 1):
    a, b = host_ge[k], host_ge[k + 1]
    j = bisect.bisect_left(gs, a)
    if j < len(gs) and gs[j] < b:
        ds = gs[j]
        i0 = bisect.bisect_left(call_s, ds); i1 = bisect.bisect_left(call_s, b)
        last = None
        for i in range(i0, i1):
            if calls[i][2] == "cudaMemcpy":
                last = i
        for i in range(i0, (last if last is not None else i1)):
            drafter_window.add(i)

# ------------------------------------------------------------------------------------- simulate
# eager body of the indexer/compressor layers under F9 stage B/C: launches 16 .. 16 + (n - 38) of
# an attention range with n > 38 launches (the head is ~16 launches, a plain layer 38), plus the
# non-launch calls between them
eager_body = set()
_ord = collections.Counter()
for idx, (s_, e_, n_, c_) in enumerate(calls):
    L_, ph_, aj_, bl_ = call_info[idx]
    if ph_ != "attn" or att_launch[aj_] <= 38:
        continue
    k = _ord[aj_]
    if 16 <= k < 16 + att_launch[aj_] - 38:
        eager_body.add(idx)
    if n_.startswith("cudaLaunchKernel"):
        _ord[aj_] += 1
# scenario G: targeted fusion groups. A pair (a -> b) of consecutive kernels on one logical stream joins when
# (a, b) matches an enabled group and no event wait on that stream is issued between their launches.
FUSE_PAIRS = {
    "dense": [(r"^prepare$", r"^mx_project$"), (r"^mx_project$", r"^mx_sum$")],
    "prep": [(r"^prepare$", r"^mx_project$")],
    "dot": [(r"^stable_dot$", r"^mx_sum$")],
    "hop": [(r"^hop_poll_kernel$", r"^(hop_interleave_split|prepare|scatter_peer)$"),
            (r"^(mx_sum|normalize_rows_v2|rotate_output|mx_project)$", r"^(hop_push_kernel|hop_signal_kernel)$")],
    "entry": [(r"^mx_sum$", r"^(route_topk_kernel|mix_update|normalize_rows_v2|qkv_prep)$")],
    "markov": [(r"^(markov_parts2?|finish_parts2?)$", r"^(markov_parts2?|finish_parts2?)$")],
    "expert": [(r"^(rotate_input|project|prepare_down)$", r"^(project|prepare_down|rotate_output)$"),
               (r"^scatter_peer$", r"^finish$")],
    "attn": [(r"^(qkv_prep|fast_\w+)$", r"^(fast_\w+|window_out_rot)$")],
    "hopb": [(r"^hop_poll_kernel$", r"^(hop_interleave_split|prepare|mx_project|scatter_peer)$"),
             (r"^mx_sum$", r"^hop_signal_kernel$")],
    "entryb": [(r"^mx_sum$", r"^(route_topk_kernel|mix_update|normalize_rows_v2)$")],
}
fuse_rules = [(re.compile(a), re.compile(b), g) for g in FUSE_GROUPS.split(",") if g for a, b in FUSE_PAIRS[g]]
fused_away = set()      # correlation ids whose launch is joined into the previous member's launch
fused_sum = set()       # joined mx_project -> mx_sum (FUSE_SUM_US)
fused_group_count = collections.Counter()
_wait_idx = collections.defaultdict(list)
for idx, (s_, e_, n_, c_) in enumerate(calls):
    if c_ in waits:
        _wait_idx[waits[c_][0]].append(idx)
_by_stream = collections.defaultdict(list)
for o in ops.values():
    if o.corr in corr_idx:
        _by_stream[o.ls].append(o)
for st, v in _by_stream.items():
    v.sort(key=lambda o: o.s)
    wl = _wait_idx.get(st, [])
    for a, b in zip(v, v[1:]):
        if a.kind != "k" or b.kind != "k":
            continue
        ia, ib = corr_idx[a.corr], corr_idx[b.corr]
        if ib <= ia or bisect.bisect_right(wl, ib) - bisect.bisect_right(wl, ia) > 0:
            continue
        if FUSE_LAYERS and not (in_target_layers(calls[ia][0]) and in_target_layers(calls[ib][0])):
            continue
        for ra, rb, g in fuse_rules:
            if ra.search(a.name) and rb.search(b.name):
                fused_away.add(b.corr); fused_group_count[g] += 1
                if a.name == "mx_project" and b.name == "mx_sum":
                    fused_sum.add(b.corr)
                break
# scenario R with R_EXPERT_US: the expert-projection kernels of the 40 target layers
r_expert = set()
if R_EXPERT_US:
    r_expert = {o.corr for o in ops.values() if o.kind == "k" and o.name.startswith("project")
                and o.corr in api and in_target_layers(api[o.corr][0])}
    print(f"  R_EXPERT_US {R_EXPERT_US}: {len(r_expert)} expert-projection kernels in the target layers")
SCENARIOS = {
    "G": {"untr", "G"}, "PG": {"untr", "P", "G"}, "SPG": {"untr", "S", "P", "G"}, "PGR": {"untr", "P", "G", "R"},
    "PX": {"untr", "P", "X"}, "PGRX": {"untr", "P", "G", "R", "X"}, "freePX": {"untr", "free", "P", "X"},
    "W": {"untr", "W"}, "PR": {"untr", "P", "R"}, "PT": {"untr", "P", "T"}, "PD": {"untr", "P", "D"}, "PE": {"untr", "P", "E"},
    "base": set(), "untraced": {"untr"}, "free": {"untr", "free"}, "freeP": {"untr", "free", "P"},
    "A": {"untr", "A"}, "A_all": {"untr", "Aall"}, "B": {"untr", "B"}, "AB": {"untr", "A", "B"},
    "T": {"untr", "T"}, "D": {"untr", "D"}, "L0": {"untr", "L0"}, "ABT": {"untr", "A", "B", "T"},
    "A_allBT": {"untr", "Aall", "B", "T"}, "P": {"untr", "P"}, "AP": {"untr", "A", "P"},
    "ABTP": {"untr", "A", "B", "T", "P"}, "E": {"untr", "E"}, "C": {"untr", "C"}, "S": {"untr", "S"}, "SA": {"untr", "S", "A"}, "SABT": {"untr", "S", "A", "B", "T"}, "SABTP": {"untr", "S", "A", "B", "T", "P"}, "SP": {"untr", "S", "P"}, "R": {"untr", "R"}, "SR": {"untr", "S", "R"}, "SRABTP": {"untr", "S", "R", "A", "B", "T", "P"}, "freeSRP": {"untr", "free", "S", "R", "P"}, "freeS": {"untr", "free", "S"}, "freeSR": {"untr", "free", "S", "R"}, "SPfull": {"untr", "S", "P"},
}

dw_hits = collections.Counter()  # scenario W: matching kernels replayed

def simulate(scn):
    F = SCENARIOS[scn]
    untr = "untr" in F
    G = GRAPH_US * 1000
    t = calls[0][0]
    prev_end_orig = calls[0][0]
    ft = collections.defaultdict(float)     # stream -> completion time of all its ordered work
    last_op_end = collections.defaultdict(float)  # stream -> end of its last op
    pend = collections.defaultdict(float)   # stream -> max over waits since its last op
    ev_time = {}                            # eventId -> completion captured at the last record
    newend = {}
    covered_run = False
    graph_launches = 0
    for idx, (s, e, n, c) in enumerate(calls):
        gap = s - prev_end_orig
        dur = e - s
        prev_end_orig = e
        L, ph, aj, blocking = call_info[idx]
        if untr:
            if n == "cuKernelGetName":
                dur = 0
            elif n.startswith("cudaLaunchKernel"):
                dur = max(300, dur - DELTA_LAUNCH * 1000)
            else:
                dur = max(100, dur - DELTA_OTHER * 1000)
        if "S" in F and idx in sync_async:
            blocking = False
            dur = min(dur, 3000)
        if "R" in F and blocking and ph == "res_wait":
            blocking = False
            dur = min(dur, 3000)
        cov = False
        if not blocking and "untr" in F:
            if F & {"A", "Aall", "L0"} and ph in ("attn", "expand", "moe_entry") and L is not None and 0 <= L <= 39:
                if "L0" not in F or L in (0, 1, 19, 20):
                    cov = "Aall" in F or idx not in eager_body
            if "B" in F and ph == "res" and L is not None and 0 <= L <= 39:
                cov = True
            if "T" in F and ph == "tail":
                cov = True
            if "D" in F and idx in drafter_window:
                cov = True
            if "free" in F:
                cov = True
        if cov:
            # one replay per contiguous covered run (the host-side tail and drafter have no graph cost)
            if not covered_run and "free" not in F and not (ph == "tail" and F & {"T", "D"}):
                gap = G; graph_launches += 1
            else:
                gap = 0
            dur = 0
            covered_run = True
        else:
            covered_run = False
        if "E" in F and n.startswith("cudaLaunchKernel"):
            dur = max(300, dur - DELTA_E * 1000)
        if "C" in F and n.startswith("cudaLaunchKernel"):
            dur = dur / FUSE
        joined = "G" in F and c in fused_away
        if joined:
            gap = 0; dur = 0
        ns = t + gap
        ne = ns + dur
        # GPU side of this call
        o = ops.get(c)
        if o is not None:
            st = o.ls
            if "P" in F and (PDL_RE is None or (o.kind == "k" and PDL_RE.search(o.name))):
                b2b = B2B_PDL * 1000
            else:
                b2b = (B2B / FUSE if "C" in F else B2B) * 1000
            if joined:
                b2b = 0
            issue = ns + (min(dur, 3000) if blocking else dur)
            start = max(issue + (0 if joined else LAUNCH_LAT * 1000), last_op_end[st] + b2b, pend[st])
            # legacy implicit sync
            d = dev_of_stream.get(st, o.dev)
            fl = 3 if st in NULLS else flag.get(st, 1)
            if fl == 3:
                for s2, f2 in last_op_end.items():
                    if s2 != st and dev_of_stream.get(s2) == d and (flag.get(s2, 1) == 1 and s2 not in NULLS):
                        start = max(start, f2 + b2b)
            elif fl == 1:
                nl = null_stream.get(d)
                if nl is not None:
                    start = max(start, last_op_end[nl] + b2b)
            dur_g = (o.e - o.s) * (GPU_SCALE if (untr and o.kind == "k") else 1.0)
            if "X" in F and o.kind == "c" and o.bytes >= (8 << 20) and int(o.ck) in X_CK:
                dur_g = 0  # scenario X: expert fetches (H2D / P2P >= 8 MiB) free
            if joined and c in fused_sum:
                dur_g += FUSE_SUM_US * 1000
            if ("W" in F and o.kind == "k" and DW_RE is not None and idx in drafter_window and o.dev == int(DW_DEV)
                    and DW_RE.search(f"{o.name} {o.grid}")):
                dur_g = dur_g * DW_SCALE + DW_ADD_US * 1000
                dw_hits[scn] += 1
            if "R" in F and c in r_expert:
                dur_g += R_EXPERT_US * 1000
            end = start + dur_g
            if o.prod is not None and o.prod.corr in newend:
                end = max(start + POLL_MIN * 1000, newend[o.prod.corr] + o.hop)
            o.ns, o.ne = start, end
            if "S" in F and idx in sync_async and o.ck == 2:
                for d2, nl in null_stream.items():
                    if d2 != o.dev:
                        pend[nl] = max(pend[nl], end + EVENT_LAT * 1000)
            newend[c] = end
            last_op_end[st] = end
            pend[st] = 0
            ft[st] = max(ft[st], end)
        if c in records:
            st, ev = records[c]
            ev_time[ev] = max(last_op_end[st], pend[st])
        if c in waits:
            st, ev = waits[c]
            if ev in ev_time:
                pend[st] = max(pend[st], ev_time[ev] + EVENT_LAT * 1000)
        if blocking:
            comp = None
            if c in evsync:
                comp = ev_time.get(evsync[c])
            elif c in ssync:
                comp = max(last_op_end[ssync[c]], pend[ssync[c]])
            elif o is not None:
                comp = o.ne
            nb = min(dur, 3000)
            if comp is not None:
                ne = max(ns + nb, comp + WAKE * 1000)
            else:
                ne = ns + dur
        t = ne
    # step times: device-0 target gather_embed starts
    st0 = sorted(o.ns for _, o in ge0 if hasattr(o, "ns") and o.ns is not None)
    return st0, graph_launches

for o in ops.values():
    o.ns = None; o.ne = None
orig = [o.s for _, o in ge0]
orig_steps = [(b - a) / 1e6 for a, b in zip(orig, orig[1:])]
# drop the first and last two steps (capture edges)
def mean_mid(v):
    v = v[2:-2]
    return sum(v) / len(v)
print(f"{PATH}: {len(orig)} target steps, traced step {mean_mid(orig_steps):.3f} ms; pollers {npoll}, matched to a producer {nmatched}")
if any("G" in SCENARIOS[s] for s in SCEN):
    nst = max(1, len(orig) - 1)
    print(f"  G groups {FUSE_GROUPS}: launches joined per step {len(fused_away) / nst:.0f} "
          f"({', '.join(f'{g} {n / nst:.0f}' for g, n in fused_group_count.most_common())}); FUSE_SUM_US {FUSE_SUM_US}")
base_ms = None
for scn in SCEN:
    for o in ops.values():
        o.ns = None; o.ne = None
    st0, gl = simulate(scn)
    steps = [(b - a) / 1e6 for a, b in zip(st0, st0[1:])]
    m = mean_mid(steps)
    if base_ms is None and scn == "base":
        base_ms = m
    extra = f", graph replays/step {gl / max(1, len(steps)):.0f}" if gl else ""
    if dw_hits[scn]:
        extra += f", W kernels changed/step {dw_hits[scn] / max(1, len(steps)):.1f}"
    print(f"  {scn:9} step {m:7.3f} ms{extra}")
