#!/usr/bin/env python3
"""usage: nsys_idle_ledger.py <sqlite> [--json out.json] [--csv out.csv] [--top N] [--layers] [--pairs]

Per-step, per-layer idle ledger for both GPUs of a WW_NVTX=1 decode capture (light trace:
`nsys launch -t cuda,nvtx`, exported with `nsys export --type sqlite`). Standard library only;
opens the export read-only.

DEFINITIONS
  busy   a kernel runs on the device (kernels only, as in nsys_families.py; copies and memsets
         are *not* busy: they are what an idle device may be waiting on).
  idle   every other instant inside the device's full steps. Step k on device d runs from the
         start of its k-th `gather_embed` kernel to the start of the next one; only full steps
         are counted, and all figures are ms per step (mean over the captured steps).
  layer  the target layer whose host ranges were open when the work that ends the gap was
         launched (count of engine-thread `attention` ranges since the step's gather_embed
         launch; 'pre' = before layer 0, 'tail' = after layer 39's MoE: head, sampling,
         drafter, scheduler). Owner of layers 0-19 = device 0 (host GPU 1), 20-39 = device 1
         (host GPU 2); the other device is the peer.
  phase  NVTX path of that launch: attn (attention/attn_q), expand (between attention and
         moe), moe_entry (router, shared expert, staging: `moe` outside res_*), res_acquire,
         res_launch (expert pass), res_finish, tail.

ATTRIBUTION (critical path of the kernel that ends each idle gap)
  For every idle gap [a, b) on device d, take the op that starts at b (the next kernel on d) and
  ask what was binding it. Its candidate constraints are
    - its launch call on the host (API start),
    - the previous op on its logical stream and on its physical stream (stream order),
    - every cudaStreamWaitEvent issued on its logical stream since the previous op: the event's
      latest cudaEventRecord before the wait identifies the producer = the last op issued on the
      recorded stream before the record (following wait->record chains through streams that
      carry no op).
  The constraint that is satisfied LAST binds. [binding time, b) is latency (launch latency, or
  hop latency if the binding producer is on the other device / is a peer copy). [a, binding
  time) is charged to the binding constraint:
    - launch: the host had not issued the work yet -> classified by what the engine thread was
      doing at each instant (API call, NVTX range) -> category (b) or (c);
    - producer op running during the interval -> its class (kernel on the other GPU by phase,
      peer wire copy, expert fetch copy, own-stream copy, memset);
    - producer op not started yet -> recurse: why was the producer not running (depth <= 8).
  Logical streams of peer copies: CUPTI reports cudaMemcpyPeerAsync on an internal stream of the
  source context, while the engine records/waits on its own copy streams. The logical stream of
  such a copy is taken from the cudaEventRecord the engine issues right after the copy call (the
  next record within 4 API calls; else the stream of the cudaStreamWaitEvent right before it).
  This is a heuristic; the count of copies it could not map is printed (`unmapped`).

TAXONOMY (each idle ns gets exactly one cause)
  (a) other GPU         waiting on a cross-device dependency: a kernel of the other GPU (by its
                        phase: owner attention/indexer, owner router/dense, peer TP-dense half,
                        expert pass, residual/hc, drafter/head), a peer wire copy (TP-dense wires,
                        route/x staging, collect) or a P2P expert fetch in flight on the copy
                        engine; plus the hop latency after the producer finished.
  (b) host              the next work was not issued because the engine thread was
                        b1 blocked in the route read-back (cudaEventSynchronize inside res_wait),
                        b2 in the expert acquisition / launch decision (res_acquire, res_launch,
                           res_finish host code and their non-allocator API),
                        b3 in the allocator or a memory query (cudaMalloc/Free/MemGetInfo/Event*),
                        b4 in another blocking call (cudaEventSynchronize outside res_wait,
                           synchronous cudaMemcpy),
                        b5 in the step tail (head, sampling, drafter host, scheduler; drafter MoE
                           ranges routes/router_wait/ep_*).
  (c) issue-bound       the engine thread was issuing launches/records/async copies or running
                        host code between them in attention / expand / moe entry (launch gaps),
                        plus launch-to-start latency after a host-bound launch.
  (d) copy-engine only  the device's own stream (or a same-device copy stream) runs a copy the
                        next kernel waits for: H2D expert fetch, P2P expert fetch landing on the
                        compute stream, small H2D/D2H, memset.
  (e) both idle         reported as a cross-cut: for every cause, the share of it during which
                        the other GPU is idle too; and a separate both-idle ledger (each
                        both-idle instant charged to the cause of the device that resumes first).

CRITICAL PATH (printed after the ledger)
  Per-GPU idle double-counts: while one GPU waits on the other, that time is on the step only if
  the GPU it waits on is itself on the step's critical path. The tool therefore also walks each
  step backward from the next step's gather_embed (device 0) with the same binding rule and splits
  the step exactly into: kernels on the path (by device and class), copies on the path, host on the
  path (engine thread critical back to its last blocking wait that actually blocked), cross-device
  hop latency (event signal -> peer copy start, copy end -> consumer start; with counts and us per
  hop) and same-device back-to-back / launch latency. Removing an off-path idle block does not
  shorten the step; removing an on-path block shortens it until a near-critical path takes over.

HEURISTICS (explicit)
  - a dependency whose producer ended after the op started is dropped (clock skew, or a legacy
    implicit dependency that does not exist for that pair); tolerance 1 us;
  - legacy NULL-stream implicit dependencies are modelled per device (see `implicit_deps`); the
    printed start-lag distribution is the evidence that the ones that bind are real;
  - expert fetches = copies > 4 MB (13.3 MB each); copy roles come from the NVTX path at launch;
  - the layer owner is fixed (layers 0-19 device 0, 20-39 device 1);
  - WW_UPLOAD_STREAM's per-device copy stream (inferred: an engine stream the context flags non-blocking
    that carries only <= 32 KiB H2D/D2H cudaMemcpyAsync copies) has no implicit legacy dependency in
    either direction; its attention uploads and router read-back are joined by their events (legacy waits
    `copied`, the stream waits `topk_done`, the host waits `ready`), and its copies are labelled
    "(upload stream)". Captures without it are analysed exactly as before.

VALIDATION (printed): the step interval, per-GPU kernel-busy / alone / both / neither times
(nsys_families.py definitions), the res_wait host time (nsys_route_readback.py) and the owner
idle inside res_wait split by the ledger's causes (compare nsys_wait_split.py), plus the closure
check: attributed idle = step window - kernel-busy, per device.

Debug: LEDGER_DEBUG=<cause prefix> prints the first gaps attributed to that cause with their
dependencies; LEDGER_DEBUG_MAP=1 prints peer copies whose logical stream could not be mapped.
Never write exports or outputs of this tool into the repository: an nsys export contains the
container environment (including keys); keep exports in /tmp or the gitignored results dirs.
"""
import bisect, collections, json, re, sqlite3, sys
from typing import Any, Callable

# ------------------------------------------------------------------------------------------- args
argv = sys.argv[1:]
def opt(name: str, default: Any = None, cast: Callable[[str], Any] = str) -> Any:
    if name in argv:
        i = argv.index(name); v = argv[i + 1]; del argv[i:i + 2]; return cast(v)
    return default
JSON_OUT = opt("--json"); CSV_OUT = opt("--csv"); TOP = opt("--top", 12, int)
LAYERS = "--layers" in argv
PAIRS = "--pairs" in argv  # per-kernel-pair breakdown of the on-path back-to-back gaps + tail
argv = [a for a in argv if a not in ("--layers", "--pairs")]
if not argv:
    sys.exit(__doc__)
PATH = argv[0]
db = sqlite3.connect(f"file:{PATH}?mode=ro", uri=True)
names = dict(db.execute("select id,value from StringIds"))

# ------------------------------------------------------------------------------------- host side
api = {}  # corr -> (start, end, name, tid); nsys may record a call twice (outer + versioned): keep longest
for s, e, n, c, g in db.execute("select start,end,nameId,correlationId,globalTid from CUPTI_ACTIVITY_KIND_RUNTIME"):
    if c not in api or e - s > api[c][1] - api[c][0]:
        api[c] = (s, e, re.sub(r"_v\d+$", "", names[n]), g)
MAIN = collections.Counter(v[3] for v in api.values()).most_common(1)[0][0]
calls = sorted((s, e, n, c) for c, (s, e, n, g) in api.items() if g == MAIN)
call_s = [x[0] for x in calls]

nv = sorted((s, e, t) for s, e, t, g in db.execute(
    "select start,end,coalesce(text,(select value from StringIds where id=textId)),globalTid "
    "from NVTX_EVENTS where end is not null and eventType=59") if g == MAIN)
# flatten nested ranges into non-overlapping pieces carrying the innermost path
pieces = []; stack = []
def _emit(a, b):
    if b > a:
        pieces.append((a, b, "/".join(x[2] for x in stack)))
cur = nv[0][0] if nv else 0
for s, e, t in nv + [(1 << 62, 1 << 62, None)]:
    while stack and stack[-1][1] <= s:
        _emit(cur, stack[-1][1]); cur = stack[-1][1]; stack.pop()
    if t is None:
        break
    _emit(cur, s); cur = s; stack.append((s, e, t))
piece_s = [p[0] for p in pieces]
def path_at(t):
    i = bisect.bisect_right(piece_s, t) - 1
    if i >= 0 and pieces[i][0] <= t < pieces[i][1]:
        return pieces[i][2]
    return ""

DRAFT_RANGES = ("routes", "router_wait", "ep_groups", "ep_cold", "ep_hot")
att_starts = [s for s, e, t in nv if t == "attention"]
moe_ranges = sorted((s, e) for s, e, t in nv if t == "moe")
moe_s = [x[0] for x in moe_ranges]

# ------------------------------------------------------------------------------------- GPU side
class Op:
    __slots__ = ("start", "end", "dev", "pstream", "lstream", "corr", "kind", "name", "bytes", "ckind", "L", "Le", "i")
ops = []
for s, e, d, st, n, c in db.execute("select start,end,deviceId,streamId,shortName,correlationId from CUPTI_ACTIVITY_KIND_KERNEL"):
    o = Op(); o.start, o.end, o.dev, o.pstream, o.lstream, o.corr = s, e, d, st, st, c
    o.kind, o.name, o.bytes, o.ckind = "kernel", names[n], 0, 0; ops.append(o)
for s, e, d, st, c, k, b in db.execute("select start,end,deviceId,streamId,correlationId,copyKind,bytes from CUPTI_ACTIVITY_KIND_MEMCPY"):
    o = Op(); o.start, o.end, o.dev, o.pstream, o.lstream, o.corr = s, e, d, st, st, c
    o.kind, o.name, o.bytes, o.ckind = "copy", "copy", b, k; ops.append(o)
for s, e, d, st, c, b in db.execute("select start,end,deviceId,streamId,correlationId,bytes from CUPTI_ACTIVITY_KIND_MEMSET"):
    o = Op(); o.start, o.end, o.dev, o.pstream, o.lstream, o.corr = s, e, d, st, st, c
    o.kind, o.name, o.bytes, o.ckind = "memset", "memset", b, 0; ops.append(o)
for o in ops:
    a = api.get(o.corr)
    o.L, o.Le = (a[0], a[1]) if a else (o.start, o.start)
DEVS = sorted({o.dev for o in ops if o.kind == "kernel"})
null_stream = dict(db.execute("select deviceId,nullStreamId from TARGET_INFO_CUDA_CONTEXT_INFO"))

# event records and stream waits (stream ids are unique across contexts)
records = {}  # corr -> (api start, stream, eventId)
for st, c, ev in db.execute("select streamId,correlationId,eventId from CUPTI_ACTIVITY_KIND_CUDA_EVENT"):
    if c in api:
        records[c] = (api[c][0], st, ev)
rec_by_ev = collections.defaultdict(list)
for c, (t, st, ev) in records.items():
    rec_by_ev[ev].append((t, c))
for v in rec_by_ev.values():
    v.sort()
waits = []  # (api start, stream, eventId, corr)
for st, c, ev in db.execute("select streamId,correlationId,eventId from CUPTI_ACTIVITY_KIND_SYNCHRONIZATION where syncType=2"):
    if c in api:
        waits.append((api[c][0], st, ev, c))

wait_by_corr = {w[3]: w for w in waits}
# WW_UPLOAD_STREAM (r73, docs/notes/upload-stream-2026-12-07.md): the per-device copy stream `up` carries the
# attention uploads (small H2D, cudaMemcpyAsync) and, with `attn,route`, the router read-back D2H, each
# followed by a cudaEventRecord on it (`copied` / `ready`); the legacy stream waits `copied`, `up` waits
# `topk_done`, and the host waits `ready` (cudaEventSynchronize in res_wait). It is created non-blocking, so
# it has NO legacy implicit synchronization with the NULL stream in either direction: a NULL-stream kernel
# never waits for a copy on it just because the copy was issued earlier (and vice versa); the real edges
# are the event waits above. Inferred like the other side streams, from the trace: an engine stream (some
# event is recorded on it) whose context flags it non-blocking and whose ops are all <= 32 KiB H2D/D2H
# cudaMemcpyAsync copies. Empty for captures without the upload stream (output unchanged there).
try:
    _flag = dict(db.execute("select streamId,flag from TARGET_INFO_CUDA_STREAM"))
except sqlite3.Error:
    _flag = {}
_rec_streams = {st for _t, st, _ev in records.values()}
_ops_by_stream = collections.defaultdict(list)
for o in ops:
    _ops_by_stream[(o.dev, o.pstream)].append(o)
UPLOAD_STREAMS = {}  # physical stream id -> device
for (dv, st), v in _ops_by_stream.items():
    if (st in _rec_streams and _flag.get(st) == 2 and st != null_stream.get(dv)
            and all(o.kind == "copy" and o.ckind in (1, 2) and o.bytes <= 32768
                    and o.corr in api and api[o.corr][2] == "cudaMemcpyAsync" for o in v)):
        UPLOAD_STREAMS[st] = dv
# logical stream of copies issued on a non-null stream: the record right after the copy call
corr_idx = {c: i for i, (s, e, n, c) in enumerate(calls)}
unmapped_L = []
NEUTRAL = ("cudaGetDevice", "cudaSetDevice", "cuKernelGetName", "cudaGetLastError", "cudaPeekAtLastError")
import os
DEBUG_MAP = os.environ.get('LEDGER_DEBUG_MAP')
for o in ops:
    if o.kind != "copy" or o.pstream == null_stream.get(o.dev) or o.corr not in corr_idx:
        continue
    i = corr_idx[o.corr]; found = None
    seen = 0
    for j in range(i + 1, min(i + 16, len(calls))):
        nm = calls[j][2]
        if nm in NEUTRAL:
            continue
        if nm == "cudaEventRecord" and calls[j][3] in records:
            found = records[calls[j][3]][1]; break
        seen += 1
        if nm.startswith(("cudaLaunch", "cudaMemcpy")) or seen > 3:
            break
    if found is None:  # copies issued right after a stream wait (possibly several in a row)
        for j in range(i - 1, max(i - 16, -1), -1):
            if calls[j][2] == "cudaStreamWaitEvent":
                w = wait_by_corr.get(calls[j][3])
                if w: found = w[1]
                break
            if not (calls[j][2] in NEUTRAL or calls[j][2].startswith(("cudaMemcpyPeerAsync", "cudaMemcpyAsync"))):
                break
    if found is None:
        unmapped_L.append(o.L)
        if DEBUG_MAP: print("UNMAPPED", o.L, o.ckind, o.bytes, [calls[j][2] for j in range(max(0, i - 4), min(len(calls), i + 5))])
    else:
        o.lstream = found

# per-stream item lists (logical) and physical op order
items = collections.defaultdict(list)  # stream -> [(api time, kind, obj)]
for o in ops:
    items[o.lstream].append((o.L, 0, o))
for w in waits:
    items[w[1]].append((w[0], 1, w))
for st in items:
    items[st].sort(key=lambda x: (x[0], x[1]))
item_t = {st: [x[0] for x in v] for st, v in items.items()}
phys = collections.defaultdict(list)
for o in ops:
    phys[(o.dev, o.pstream)].append(o)
for k in phys:
    phys[k].sort(key=lambda o: (o.L, o.start))
prev_phys = {}
for k, v in phys.items():
    for a, b in zip(v, v[1:]):
        prev_phys[id(b)] = a
# Legacy default stream semantics: the engine issues on each context's NULL stream, which waits for
# all earlier work on the context's blocking streams and vice versa. CUPTI executes peer copies on
# an internal stream of the source context (s11 / s18 here), so a kernel on that device's NULL
# stream also waits for peer copies issued before it (and those copies wait for earlier NULL-stream
# work). Modelled as an implicit dependency on the last op issued on each other physical stream of
# the same device.
phys_L = {k: [o.L for o in v] for k, v in phys.items()}
def implicit_deps(o):
    out = []
    if o.pstream in UPLOAD_STREAMS:  # non-blocking: no implicit legacy dependency
        return out
    nul = null_stream.get(o.dev)
    for (dv, ps), v in phys.items():
        if dv != o.dev or ps == o.pstream or ps in UPLOAD_STREAMS:
            continue
        if o.pstream != nul and ps != nul:
            continue
        j = bisect.bisect_left(phys_L[(dv, ps)], o.L) - 1
        if j >= 0:
            out.append(v[j])
    return out

_resolve_memo = {}
def producer_of_record(rc, depth=0):
    """Op whose completion fires the event recorded by call rc (None if the stream was empty)."""
    if rc in _resolve_memo:
        return _resolve_memo[rc]
    t, st, ev = records[rc]
    res = None
    lst = items.get(st, [])
    j = bisect.bisect_left(item_t.get(st, []), t) - 1
    while j >= 0 and depth < 12:
        tt, kind, obj = lst[j]
        if kind == 0:
            res = obj; break
        wr = record_for_wait(obj)
        if wr is not None:
            res = producer_of_record(wr, depth + 1)
            break
        j -= 1
    _resolve_memo[rc] = res
    return res
def record_for_wait(w):
    t, st, ev, c = w
    r = rec_by_ev.get(ev)
    if not r:
        return None
    j = bisect.bisect_left(r, (t, -1)) - 1
    return r[j][1] if j >= 0 else None

SKEW = 1000  # ns
_deps_memo = {}
legacy_dep = set()  # (id(op), id(dep)) pairs that exist only through legacy-stream implicit sync
def deps(o):
    """(prev op on logical stream, prev op on physical stream, [producers of waited events])."""
    if id(o) in _deps_memo:
        return _deps_memo[id(o)]
    lst = items[o.lstream]; tl = item_t[o.lstream]
    j = bisect.bisect_left(tl, o.L)
    while j < len(lst) and lst[j][2] is not o:
        j += 1
    prods = []; prev = None; k = j - 1
    while k >= 0:
        tt, kind, obj = lst[k]
        if kind == 0:
            prev = obj; break
        rc = record_for_wait(obj)
        if rc is not None:
            p = producer_of_record(rc)
            if p is not None:
                prods.append(p)
        k -= 1
    # A dependency that ended after the op started cannot have been binding (clock skew between
    # devices, or an implicit legacy dependency that does not exist for this pair): drop it.
    ok = lambda q: q is not None and q.end <= o.start + SKEW
    imp = [q for q in implicit_deps(o) if ok(q)]
    for q in imp:
        legacy_dep.add((id(o), id(q)))
    pp = prev_phys.get(id(o))
    res = (prev if ok(prev) else None, pp if ok(pp) else None, [q for q in prods if ok(q)] + imp)
    _deps_memo[id(o)] = res
    return res

# ---------------------------------------------------------------------------- steps and layers
ge = collections.defaultdict(list)
for o in ops:
    if o.kind == "kernel" and o.name == "gather_embed":
        ge[o.dev].append(o)
for d in ge:
    ge[d].sort(key=lambda o: o.start)
steps_dev = {d: len(ge[d]) - 1 for d in DEVS}
NSTEPS = min(steps_dev.values())
host_step = sorted(o.L for o in ge[DEVS[0]])  # host time each step's target pass is issued

def layer_of(t):
    """Layer index of host time t within its step: -1 pre, 0..39, 40 = tail."""
    j = bisect.bisect_right(host_step, t) - 1
    if j < 0:
        return None
    lo = bisect.bisect_left(att_starts, host_step[j])
    hi = bisect.bisect_right(att_starts, t)
    n = hi - lo
    if n <= 0:
        return -1
    if n >= 40:  # after layer 39's attention: tail once its moe range has ended
        k = bisect.bisect_right(moe_s, t) - 1
        if k >= 0 and moe_ranges[k][1] < t and moe_ranges[k][0] >= att_starts[hi - 1]:
            return 40
        return 39
    return n - 1
def owner(layer):
    if layer is None or layer < 0 or layer > 39:
        return None
    return DEVS[0] if layer < 20 else DEVS[-1]
def phase_of_path(p, layer):
    if layer == 40 or any(x in p for x in DRAFT_RANGES):
        return "tail"
    if layer == -1:
        return "pre"
    for key in ("res_acquire", "res_launch", "res_finish", "res_wait", "attn_q", "attention"):
        if key in p.split("/"):
            return {"attn_q": "attn", "attention": "attn"}.get(key, key)
    if p.startswith("moe"):
        return "moe_entry"
    return "expand"  # between attention and moe (residual, hyper-connection, Engram) or between layers

DENSE = re.compile(r"^(mx_project|mx_sum|mx_retile|stable_dot|prepare|interleave|pack_bf16|unpack_bf16|unpack_cols|round_bf16|unpack|quantize_input)$")
EXPERT = re.compile(r"^(project|project_gate_up_fused|project_down_fused|prepare_down|rotate_input|rotate_input_staged|rotate_output|swiglu|scatter_sum.*|reduce_rows.*|finish|finish_peer|finish_gather|scatter_peer.*|zero_slots|write_descriptors|build_decode_descriptors.*|pd_.*|f32_to_half_kernel|slot_table_set)$")
_ctx_memo = {}
def op_ctx(o):
    if id(o) not in _ctx_memo:
        p = path_at(o.L); l = layer_of(o.L)
        _ctx_memo[id(o)] = (p, l, phase_of_path(p, l))
    return _ctx_memo[id(o)]
HOP_POLL = re.compile(r"hop_poll_kernel")
HOP_PUSH = re.compile(r"hop_push_kernel|hop_signal_kernel")
def kernel_class(o):
    """What a kernel is doing, from its launch context and name."""
    p, l, ph = op_ctx(o)
    # R4-9 hop fusion (WW_HOP_FUSION): the one-CTA poller's whole span is a
    # cross-device wait ("flag wait", read it as hop latency), the push /
    # signal kernels are the wire (SM stores over P2P).
    if HOP_POLL.search(o.name):
        return f"flag wait ({ph})"
    if HOP_PUSH.search(o.name):
        return f"SM push wire ({ph})"
    role = "owner" if owner(l) == o.dev else ("peer" if owner(l) is not None else "")
    if ph == "attn":
        if role == "peer":
            return "peer TP-dense half"
        return "owner attention/indexer" if not DENSE.match(o.name) else "owner attention dense"
    if ph in ("res_launch", "res_finish", "res_acquire"):
        return "expert pass" if EXPERT.match(o.name) or o.name == "project" else f"{ph} misc"
    if ph == "moe_entry":
        return f"{role} router/shared/staging".strip()
    if ph == "expand":
        return "residual/hc/engram"
    if ph == "tail":
        return "head/sampling/drafter"
    return "embed (pre)"
def copy_class(o):
    p, l, ph = op_ctx(o)
    if o.kind == "memset":
        return "memset"
    if o.ckind == 10:
        if o.bytes > 4_000_000:
            return "P2P expert fetch"
        return {"attn": "TP-dense wire", "moe_entry": "route/x staging wire", "res_launch": "collect wire",
                "res_finish": "collect wire", "res_acquire": "staging wire"}.get(ph, f"peer wire ({ph})")
    if o.pstream in UPLOAD_STREAMS:  # WW_UPLOAD_STREAM copy stream
        if o.ckind == 1:
            return "small H2D (upload stream)"
        return "route read-back D2H (upload stream)" if ph in ("moe_entry", "res_wait") else "D2H (upload stream)"
    if o.ckind == 1:
        return "H2D expert fetch" if o.bytes > 4_000_000 else "small H2D"
    if o.ckind == 2:
        return "route read-back D2H" if ph in ("moe_entry", "res_wait") else "D2H"
    return "D2D copy"

# ---------------------------------------------------------------------------- host classification
BLOCKING = ("cudaEventSynchronize", "cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaMemcpy")
ALLOC = ("cudaMalloc", "cudaFree", "cudaMemGetInfo", "cudaMallocAsync", "cudaFreeAsync", "cudaEventQuery",
         "cudaEventCreateWithFlags", "cudaEventCreate", "cudaEventDestroy")
def host_label(apiname, p, layer):
    parts = p.split("/") if p else []
    if layer == 40 or any(x in parts for x in DRAFT_RANGES):
        return ("b", "b5 step tail / drafter host")
    if apiname in BLOCKING and "res_wait" in parts:
        return ("b", "b1 route read-back wait")
    if apiname in ALLOC:
        return ("b", f"b3 allocator/meminfo ({apiname})")
    if apiname in BLOCKING:
        where = parts[-1] if parts else "no range"
        return ("b", f"b4 host sync {apiname} ({where})")
    if any(x in parts for x in ("res_acquire", "res_launch", "res_finish", "res_wait")):
        return ("b", "b2 acquisition/launch decision (" + [x for x in parts if x.startswith("res_")][-1] + ")")
    if layer == -1:
        return ("b", "b5 step tail / drafter host")
    where = "attn" if "attn_q" in parts or "attention" in parts else ("moe entry" if "moe" in parts else "between ranges")
    return ("c", f"c host issue ({where})")
def host_segments(a, b):
    """Split [a, b) by engine-thread state -> [(s, e, cat, detail)]."""
    out = []
    t = a
    i = bisect.bisect_right(call_s, a) - 1
    if i < 0: i = 0
    while t < b:
        # current call covering t?
        while i < len(calls) and calls[i][1] <= t:
            i += 1
        if i < len(calls) and calls[i][0] <= t:
            s, e, n, c = calls[i]; seg_end = min(e, b); apiname = n
        else:
            seg_end = min(calls[i][0] if i < len(calls) else b, b); apiname = None
        # NVTX path can change inside; cut at piece boundary
        k = bisect.bisect_right(piece_s, t) - 1
        if k >= 0 and pieces[k][0] <= t < pieces[k][1]:
            seg_end = min(seg_end, pieces[k][1]); p = pieces[k][2]
        else:
            nk = k + 1
            if nk < len(pieces):
                seg_end = min(seg_end, pieces[nk][0])
            p = ""
        seg_end = max(seg_end, t + 1)
        cat, det = host_label(apiname, p, layer_of(t))
        out.append((t, min(seg_end, b), cat, det))
        t = seg_end
    return out

# ---------------------------------------------------------------------------- critical-path explain
def running_class(p, d, top_dev):
    """Cause for idle on device top_dev while producer op p runs."""
    if p.kind == "kernel":
        if p.dev != top_dev:
            return ("a", "a other GPU: " + kernel_class(p))
        return ("d", "d same-GPU other stream: " + kernel_class(p))
    cc = copy_class(p)
    if p.kind == "memset":
        return ("d", "d memset")
    if p.ckind == 10 and p.bytes > 4_000_000:
        # an expert fetch on the idle device's own compute stream is copy-engine-only time;
        # a fetch elsewhere that the device waits on is a cross-GPU dependency
        if p.dev == top_dev and p.pstream == null_stream.get(top_dev):
            return ("d", "d own-stream " + cc)
        return ("a", "a " + cc)
    if p.ckind == 10:
        return ("a", "a " + cc + " (in flight)")
    return ("d", "d " + cc)

idle_b2b = collections.Counter(); idle_b2b_n = collections.Counter(); idle_b2b_lay = collections.Counter()
def _nm(x):
    if x.kind == "copy" and x.pstream in UPLOAD_STREAMS:
        return "small H2D (up)" if x.ckind == 1 else "route D2H (up)"
    return x.name if x.kind == "kernel" else ("small H2D" if x.kind == "copy" and x.ckind == 1 and x.bytes <= 4_000_000 else x.kind + str(x.ckind))
def idle_b2b_note(q, o, a, b):
    p_, l_, ph_ = op_ctx(o)
    role = "owner" if owner(l_) == o.dev else ("peer" if owner(l_) is not None else "-")
    key = (f"{role} {ph_}", f"{_nm(q)} -> {_nm(o)}", "same stream" if q.pstream == o.pstream else f"s{q.pstream}->s{o.pstream}",
           "API open" if o.Le > q.end else "issued")
    idle_b2b[key] += b - a; idle_b2b_n[key] += 1; idle_b2b_lay[(key, l_)] += b - a
def explain(o, a, b, top_dev):
    """Segments covering [a, b) explaining why op o had not started (o.start >= b).
    Walks the chain of binding producers back in time (iteratively)."""
    out = []; depth = 0
    while b > a:
        depth += 1
        if depth > 5000:
            out.append((a, b, "x", "x unresolved (chain too long)")); break
        prev, prevp, prods = deps(o)
        cands = [("launch", o.L, None)]
        for q in (prev, prevp):
            if q is not None and q is not o:
                cands.append(("stream", q.end, q))
        for q in prods:
            if q is not o:
                cands.append(("event", q.end, q))
        kind, T, q = max(cands, key=lambda x: x[1])
        lat0 = max(a, min(T, b))
        if lat0 < b:  # binding constraint satisfied, op not started yet: latency
            if q is None:  # the launch candidate (the only one without an op)
                out.append((lat0, b, "c", "c launch-to-start latency"))
            elif q.dev != top_dev or (q.kind == "copy" and q.ckind == 10) or (o.kind == "copy" and o.ckind == 10):
                out.append((lat0, b, "a", "a hop latency (cross-device signal)"))
            else:
                out.append((lat0, b, "c", "c back-to-back gap after a same-device op"))
                if PAIRS and top_dev == o.dev:
                    idle_b2b_note(q, o, lat0, b)
        if lat0 <= a:
            break
        if q is None:
            out.extend(host_segments(a, lat0)); break
        if q.start <= a:
            cat, det = running_class(q, None, top_dev); out.append((a, lat0, cat, det)); break
        s0 = min(q.start, lat0)
        if s0 < lat0:
            cat, det = running_class(q, None, top_dev); out.append((s0, lat0, cat, det))
        o, b = q, s0
    return out

def via_of(o):
    """First-hop dependency class of the op that ends the gap (what the join was)."""
    prev, prevp, prods = deps(o)
    cands = [("launch", o.L, None)] + [("dep", q.end, q) for q in (prev, prevp) if q is not None and q is not o] + [("dep", q.end, q) for q in prods if q is not o]
    kind, T, q = max(cands, key=lambda x: x[1])
    if q is None:  # the launch candidate
        return "host launch"
    pre = "legacy-stream implicit sync on " if (id(o), id(q)) in legacy_dep and (q.lstream != o.lstream) else ""
    if q.kind == "kernel":
        return pre + ("same-stream kernel" if q.dev == o.dev else "cross-device event on kernel")
    return pre + copy_class(q)

# ---------------------------------------------------------------------------------- the ledger
kern = {d: sorted((o for o in ops if o.dev == d and o.kind == "kernel"), key=lambda o: o.start) for d in DEVS}
import os
DEBUG = os.environ.get('LEDGER_DEBUG'); dbg_n = [0]
segs = {d: [] for d in DEVS}   # (s, e, cat, detail, layer, phase, role, via, step)
for d in DEVS:
    w0 = ge[d][0].start; w1 = ge[d][-1].start
    step_starts = [g.start for g in ge[d]]
    ks = kern[d]
    busy_end = w0
    for k in ks:
        if k.start >= w0:
            break
        busy_end = max(busy_end, k.end)
    for k in ks:
        if k.start < w0:
            continue
        if k.start > w1:
            break
        if k.start > busy_end:
            a, b = busy_end, k.start
            p, l, ph = op_ctx(k)
            own = owner(l)
            role = "owner" if own == d else ("peer" if own is not None else "-")
            via = via_of(k)
            ex = explain(k, a, b, d)
            if DEBUG and any(det.startswith(DEBUG) and e - s > 15000 for s, e, cat, det in ex) and dbg_n[0] < 12:
                dbg_n[0] += 1
                pr, pp, prods = deps(k)
                print(f"DEBUG dev{d} gap {(b-a)/1e3:.1f}us next {k.name} L-a={(k.L-a)/1e3:.1f}us path={p} layer={l}")
                for q in [pr, pp] + prods:
                    if q is not None:
                        print(f"   dep {q.kind} {q.name} dev{q.dev} ls{q.lstream} ps{q.pstream} end-a={(q.end-a)/1e3:.1f} start-a={(q.start-a)/1e3:.1f} ctx={op_ctx(q)}")
                for s_, e_, c_, d_ in ex: print(f"   seg {(s_-a)/1e3:.1f}..{(e_-a)/1e3:.1f} {d_}")
            for s, e, cat, det in ex:
                if e > s:
                    st = bisect.bisect_right(step_starts, s) - 1
                    segs[d].append((s, e, cat, det, l, ph, role, via, st))
        busy_end = max(busy_end, k.end)

# Evidence for the legacy-stream implicit dependency: for ops whose binding constraint is such a
# dependency, the start-after-release lag (op start - dependency end) should be a tight few us.
leg_lag = []
for d in DEVS:
    for k in kern[d]:
        if not (ge[d][0].start <= k.start <= ge[d][-1].start):
            continue
        pr, pp, prods = deps(k)
        cands = [(k.L, None)] + [(q.end, q) for q in (pr, pp) if q is not None and q is not k] + [(q.end, q) for q in prods if q is not k]
        T, q = max(cands, key=lambda x: x[0])
        if q is not None and (id(k), id(q)) in legacy_dep and q.lstream != k.lstream and T > k.L:
            leg_lag.append(k.start - T)
leg_lag.sort()

# ------------------------------------------------------------------------------- aggregation
def ms(x, n=None):
    return x / 1e6 / (n or NSTEPS)
def merge(iv):
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out
busy = {d: merge([(k.start, k.end) for k in kern[d]]) for d in DEVS}
busy_s = {d: [x[0] for x in busy[d]] for d in DEVS}
def covered(d, a, b):
    u = busy[d]; i = max(0, bisect.bisect_right(busy_s[d], a) - 1); t = 0
    while i < len(u) and u[i][0] < b:
        t += max(0, min(u[i][1], b) - max(u[i][0], a)); i += 1
    return t
other = {DEVS[0]: DEVS[-1], DEVS[-1]: DEVS[0]}

unmapped = sum(1 for t in unmapped_L if host_step[0] <= t <= host_step[-1])
R = {"capture": PATH, "steps": NSTEPS, "devices": DEVS, "unmapped_copies": unmapped}
step_ms = {d: ms(ge[d][-1].start - ge[d][0].start, steps_dev[d]) for d in DEVS}
R["step_ms"] = step_ms
print(f"{PATH}")
print(f"full steps {NSTEPS} (per device {steps_dev}); step interval " + ", ".join(f"dev{d} {step_ms[d]:.2f} ms" for d in DEVS)
      + f"; peer copies in the window with unmapped logical stream: {unmapped}")
if UPLOAD_STREAMS:
    R["upload_streams"] = {str(st): dv for st, dv in sorted(UPLOAD_STREAMS.items())}
    print("WW_UPLOAD_STREAM copy streams (non-blocking: no legacy implicit sync; joined by their events): "
          + ", ".join(f"dev{dv} s{st}" for st, dv in sorted(UPLOAD_STREAMS.items(), key=lambda x: (x[1], x[0]))))

by_cat = {d: collections.Counter() for d in DEVS}; by_det = {d: collections.Counter() for d in DEVS}
by_det_both = {d: collections.Counter() for d in DEVS}
by_phase = {d: collections.Counter() for d in DEVS}; by_layer = {d: collections.Counter() for d in DEVS}
by_via = {d: collections.Counter() for d in DEVS}
blocks = collections.Counter(); block_n = collections.Counter()
idle_tot = {}
for d in DEVS:
    idle_sum = 0
    for s, e, cat, det, l, ph, role, via, st in segs[d]:
        dt = e - s; idle_sum += dt
        by_cat[d][cat] += dt; by_det[d][det] += dt
        by_det_both[d][det] += dt - covered(other[d], s, e)
        by_phase[d][(role, ph)] += dt
        by_layer[d][(l, cat)] += dt
        by_via[d][via] += dt
        blocks[(d, role, ph, det)] += dt
    idle_tot[d] = idle_sum
    # count gap occurrences per block key (one per gap & key)
seen = set()
for d in DEVS:
    for s, e, cat, det, l, ph, role, via, st in segs[d]:
        key = (d, role, ph, det, l, st)
        if key not in seen:
            seen.add(key); block_n[(d, role, ph, det)] += 1

CAT_NAMES = {"a": "(a) waiting on the other GPU", "b": "(b) waiting on the host", "c": "(c) issue-bound: host issue, launch and back-to-back gaps",
             "d": "(d) copy-engine only (own device)", "x": "(x) unresolved"}
print("\n== idle per GPU by cause (ms per step; 'both' = part of it while the other GPU is idle too)")
print(f"{'':58}" + "".join(f"{'dev'+str(d):>9}{'both':>7}" for d in DEVS))
print(f"{'kernel-busy':58}" + "".join(f"{ms(sum(e-s for s,e in busy[d] if ge[d][0].start <= s < ge[d][-1].start)):9.2f}{'':7}" for d in DEVS))
print(f"{'IDLE total':58}" + "".join(f"{ms(idle_tot[d]):9.2f}{ms(sum(by_det_both[d].values())):7.2f}" for d in DEVS))
R["idle_total"] = {d: ms(idle_tot[d]) for d in DEVS}
R["by_detail"] = {}
for cat in "abcdx":
    if not any(by_cat[d][cat] for d in DEVS):
        continue
    catboth = {d: sum(v for k, v in by_det_both[d].items() if k.startswith(cat)) for d in DEVS}
    print(f"{CAT_NAMES[cat]:58}" + "".join(f"{ms(by_cat[d][cat]):9.2f}{ms(catboth[d]):7.2f}" for d in DEVS))
    dets = sorted({k for d in DEVS for k in by_det[d] if k.startswith(cat)}, key=lambda k: -sum(by_det[d][k] for d in DEVS))
    for k in dets:
        if sum(ms(by_det[d][k]) for d in DEVS) < 0.02:
            continue
        print(f"   {k[:55]:55}" + "".join(f"{ms(by_det[d][k]):9.2f}{ms(by_det_both[d][k]):7.2f}" for d in DEVS))
        R["by_detail"][k] = {str(d): [round(ms(by_det[d][k]), 3), round(ms(by_det_both[d][k]), 3)] for d in DEVS}

print("\n== idle per GPU by first-hop dependency of the work that ends the gap (ms per step)")
vias = sorted({k for d in DEVS for k in by_via[d]}, key=lambda k: -sum(by_via[d][k] for d in DEVS))
for k in vias:
    print(f"   {k[:55]:55}" + "".join(f"{ms(by_via[d][k]):9.2f}" for d in DEVS))
R["by_via"] = {k: {str(d): round(ms(by_via[d][k]), 3) for d in DEVS} for k in vias}

print("\n== idle per GPU by layer phase of the work that ends the gap (role of the device in that layer; ms per step)")
phs = sorted({k for d in DEVS for k in by_phase[d]}, key=lambda k: -sum(by_phase[d][k] for d in DEVS))
for k in phs:
    print(f"   {k[0]+' '+k[1]:55}" + "".join(f"{ms(by_phase[d][k]):9.2f}" for d in DEVS))
R["by_phase"] = {f"{k[0]} {k[1]}": {str(d): round(ms(by_phase[d][k]), 3) for d in DEVS} for k in phs}

# phase x cause matrix (summed over both devices)
mat = collections.Counter()
for (d, role, ph, det), v in blocks.items():
    mat[(role, ph, det[0])] += v
print("\n== idle by (role, phase) x cause, both GPUs summed (ms per step)")
print(f"   {'':30}" + "".join(f"{c:>8}" for c in "abcd"))
for k in phs:
    row = [ms(mat[(k[0], k[1], c)]) for c in "abcd"]
    if sum(row) >= 0.05:
        print(f"   {k[0]+' '+k[1]:30}" + "".join(f"{x:8.2f}" for x in row))

print(f"\n== top {TOP} idle blocks (device, role, phase, cause): ms per step, occurrences per step, mean us")
R["top_blocks"] = []
for (d, role, ph, det), v in blocks.most_common(TOP):
    n = block_n[(d, role, ph, det)] / NSTEPS
    print(f"   dev{d} {role:5} {ph:11} {det[:52]:52} {ms(v):7.2f} {n:6.1f} {v/1e3/max(1,block_n[(d,role,ph,det)]):7.1f}")
    R["top_blocks"].append({"dev": d, "role": role, "phase": ph, "cause": det, "ms": round(ms(v), 3), "per_step": round(n, 1)})

if LAYERS:
    print("\n== idle per layer (ms per step), per device: a / b / c / d")
    for l in [-1] + list(range(41)):
        row = []
        for d in DEVS:
            row.append("/".join(f"{ms(by_layer[d][(l, c)]):.2f}" for c in "abcd"))
        print(f"   layer {('pre' if l == -1 else 'tail' if l == 40 else l)!s:>4}  " + "   ".join(f"dev{d} {r:>24}" for d, r in zip(DEVS, row)))
R["by_layer"] = {str(l): {str(d): {c: round(ms(by_layer[d][(l, c)]), 4) for c in "abcd"} for d in DEVS} for l in [-1] + list(range(41))}

# ---------------------------------------------------------------------------- both-idle ledger
# both idle instants, charged to the device whose gap ends first (the one that resumes first)
def seg_index(d):
    v = sorted(segs[d]); return v, [x[0] for x in v]
SI = {d: seg_index(d) for d in DEVS}
def cause_at(d, t):
    v, s = SI[d]; i = bisect.bisect_right(s, t) - 1
    if i >= 0 and v[i][0] <= t < v[i][1]:
        return v[i]
    return None
lo = max(ge[d][0].start for d in DEVS); hi = min(ge[d][-1].start for d in DEVS)
nboth = min(NSTEPS, *[steps_dev[d] for d in DEVS])
# walk the union of segment boundaries
bounds = sorted({x for d in DEVS for sgm in segs[d] for x in (sgm[0], sgm[1]) if lo <= x <= hi} | {lo, hi})
both = collections.Counter(); both_tot = 0
# gap end per segment: the end of the contiguous idle run containing it
run_end = {}
for d in DEVS:
    v, _ = SI[d]
    for i in range(len(v) - 1, -1, -1):
        if i + 1 < len(v) and v[i + 1][0] <= v[i][1]:
            run_end[(d, i)] = run_end[(d, i + 1)]
        else:
            run_end[(d, i)] = v[i][1]
for x, y in zip(bounds, bounds[1:]):
    if y <= x:
        continue
    m = (x + y) // 2
    cs = {}
    for d in DEVS:
        v, s = SI[d]; i = bisect.bisect_right(s, m) - 1
        if i >= 0 and v[i][0] <= m < v[i][1]:
            cs[d] = (run_end[(d, i)], v[i])
    if len(cs) == len(DEVS):
        d0 = min(cs, key=lambda d: cs[d][0])
        both[cs[d0][1][3]] += y - x; both_tot += y - x
print(f"\n== both GPUs idle (no kernel on either): {ms(both_tot):.2f} ms per step, by the cause of the device that resumes first")
for k, v in both.most_common(14):
    print(f"   {k[:60]:60} {ms(v):7.2f}")
R["both_idle"] = {"total": round(ms(both_tot), 3), "by_cause": {k: round(ms(v), 3) for k, v in both.most_common()}}

# ---------------------------------------------------------------------------- critical path
# Walk each step backward from the start of the next step's gather_embed (device 0) to the start of
# this step's: at every op take its binding constraint (the same rule as above). A binding producer
# op continues the path on that op; a binding host launch continues on the engine thread, which is
# critical back to the end of the last host call that actually blocked on the GPU (cudaEventSynchronize
# / synchronous cudaMemcpy / cudaStreamSynchronize whose awaited op ended after the call began); the
# path then continues on the awaited op. The step is thus split exactly into critical kernel time (by
# device and class), critical copy time, critical host time and critical latency.
sync_ev = {c: ev for c, ev in db.execute("select correlationId,eventId from CUPTI_ACTIVITY_KIND_SYNCHRONIZATION where syncType=1")}
copy_by_corr = {o.corr: o for o in ops if o.kind == "copy"}
blk = []  # (call end, call start, awaited op)
for (cs, ce, n, c) in calls:
    if n not in BLOCKING:
        continue
    q = None
    if n == "cudaEventSynchronize" and c in sync_ev:
        r = rec_by_ev.get(sync_ev[c])
        if r:
            j = bisect.bisect_left(r, (cs, -1)) - 1
            if j >= 0:
                q = producer_of_record(r[j][1])
    elif n == "cudaMemcpy" and c in copy_by_corr:
        q = copy_by_corr[c]
    if q is not None and q.end > cs:
        blk.append((ce, cs, q))
blk.sort(key=lambda x: x[0]); blk_e = [x[0] for x in blk]

def _ph(o):
    p, l, ph = op_ctx(o)
    role = "owner" if owner(l) == o.dev else ("peer" if owner(l) is not None else "-")
    return f"{role} {ph}" if role != "-" else ph
def _ph_host(t):
    l = layer_of(t); ph = phase_of_path(path_at(t), l)
    return ph
def _what(x):
    return kernel_class(x) if x.kind == "kernel" else copy_class(x)
def _edge(q, o):
    """Name of a cross-device hop q -> o (producer -> consumer)."""
    if o.kind == "copy" and o.ckind == 10:
        return f"{_what(o)} start after its producer"
    if q.kind == "copy" and q.ckind == 10:
        return f"consumer start after {_what(q)}"
    return f"consumer start after other-GPU kernel ({_what(q)})"
# --pairs: on-path back-to-back gaps keyed by (phase of the waiter, producer -> waiter, binding
# dependency type, stream switch, launch-call state). "launch API still open" = the waiter's
# cudaLaunchKernel call had not RETURNED when its dependency ended (the tool's launch constraint is
# the call's start, so this host time shows up as back-to-back); "pending wait" = a
# cudaStreamWaitEvent on the waiter's stream is the binding dependency (cross-stream join).
GRID = {c: (gx * gy * gz, bx * by * bz) for c, gx, gy, gz, bx, by, bz in db.execute(
    "select correlationId,gridX,gridY,gridZ,blockX,blockY,blockZ from CUPTI_ACTIVITY_KIND_KERNEL")} if PAIRS else {}
b2b = collections.Counter(); b2b_n = collections.Counter(); b2b_layer = collections.Counter()
b2b_lat = collections.defaultdict(list)
def b2b_note(q, o, a, b):
    prev, prevp, prods = deps(o)
    if q is prev and q.lstream == o.lstream:
        dep = "same stream"
    elif q is prevp:
        dep = "same physical stream"
    elif (id(o), id(q)) in legacy_dep:
        dep = "legacy implicit"
    else:
        dep = "event wait"
    sw = "" if q.pstream == o.pstream else f" (s{q.pstream}->s{o.pstream})"
    api_open = o.Le > q.end
    host = "launch API still open" if api_open else "launch issued"
    gq = GRID.get(q.corr, (0, 0))[0] if q.kind == "kernel" else 0
    key = (_ph(o), f"{q.name if q.kind == 'kernel' else _what(q)} -> {o.name if o.kind == 'kernel' else _what(o)}", dep + sw, host)
    b2b[key] += b - a; b2b_n[key] += 1
    b2b_layer[(_ph(o), layer_of(o.L))] += b - a
    b2b_lat[key].append(((b - a), max(0, o.Le - q.end), gq, (o.Le - o.L)))
crit_succ = collections.Counter()  # (segment detail, successor that waited on it) -> ns
crit_n = collections.Counter()  # hop detail -> occurrences
crit_kname = collections.Counter()  # (phase, kernel name) -> ns
def crit_walk(o_end, lo):
    """Critical-path segments (a, b, group, detail, phase) from op o_end's start back to time lo."""
    out = []
    o = o_end; t = o.start; guard = 0
    while t > lo and guard < 200000:
        guard += 1
        prev, prevp, prods = deps(o)
        cands = [("launch", o.L, None)] + [("dep", q.end, q) for q in (prev, prevp) if q is not None and q is not o] \
                + [("dep", q.end, q) for q in prods if q is not o]
        kind, T, q = max(cands, key=lambda x: x[1])
        T = min(T, t)
        if T < t:
            if q is None:  # the launch candidate
                out.append((max(T, lo), t, "L", "launch-to-start latency", _ph(o)))
            elif q.dev != o.dev or (q.kind == "copy" and q.ckind == 10) or (o.kind == "copy" and o.ckind == 10):
                out.append((max(T, lo), t, "A", "hop: " + _edge(q, o), _ph(o))); crit_n["hop: " + _edge(q, o)] += 1
            else:
                out.append((max(T, lo), t, "L", "back-to-back gap on the same device", _ph(o)))
                if PAIRS:
                    b2b_note(q, o, max(T, lo), t)
        if T <= lo:
            break
        if q is not None:  # kind == "dep"
            if q.start >= t:  # malformed ordering (clock skew): stop
                out.append((lo, T, "X", "unresolved", "-")); break
            s0 = max(q.start, lo)
            if q.kind == "kernel":
                out.append((s0, T, "K", f"dev{q.dev} " + kernel_class(q), _ph(q)))
                crit_kname[(_ph(q), q.name)] += T - s0
            else:
                cat, det = running_class(q, None, -1)
                out.append((s0, T, "C", det[2:].replace(" (in flight)", ""), _ph(q)))
            crit_succ[(out[-1][3], ("legacy-sync " if (id(o), id(q)) in legacy_dep and q.lstream != o.lstream else "") + _what(o))] += T - s0
            o, t = q, q.start
            continue
        # host-bound: the engine thread is critical back to the end of its last blocking wait
        j = bisect.bisect_right(blk_e, T) - 1
        while j >= 0 and blk[j][2].end > T:
            j -= 1
        if j < 0 or blk[j][0] <= lo:
            out.extend((a, b, "H", det, _ph_host(a)) for a, b, cat, det in host_segments(lo, T))
            break
        ce, cs, q = blk[j]
        out.extend((a, b, "H", det, _ph_host(a)) for a, b, cat, det in host_segments(ce, T))
        wake0 = max(q.end, lo)
        if wake0 < ce:
            out.append((wake0, ce, "H", "sync wake-up (" + ("route read-back" if "res_wait" in path_at(cs) else "other sync") + ")", _ph_host(cs)))
        if q.end <= lo:
            break
        s0 = max(q.start, lo)
        if q.kind == "kernel":
            out.append((s0, q.end, "K", f"dev{q.dev} " + kernel_class(q), _ph(q)))
            crit_kname[(_ph(q), q.name)] += q.end - s0
        else:
            cat, det = running_class(q, None, -1)
            out.append((s0, q.end, "C", det[2:].replace(" (in flight)", ""), _ph(q)))
        o, t = q, q.start
    return out

crit = collections.Counter(); crit_grp = collections.Counter(); crit_steps = 0; crit_ph = collections.Counter()
crit_layer = collections.Counter(); crit_host_layer = collections.Counter()
g0 = ge[DEVS[0]]
for k in range(len(g0) - 1):
    crit_steps += 1
    for a, b, grp, det, ph in crit_walk(g0[k + 1], g0[k].start):
        if b > a:
            crit[(grp, det)] += b - a; crit_grp[grp] += b - a; crit_ph[(ph, grp)] += b - a
            if PAIRS and grp in "HKL":
                crit_layer[(grp, layer_of(a))] += b - a
                if grp == "H":
                    crit_host_layer[(layer_of(a), det)] += b - a
GN = {"K": "kernels on the path", "C": "copies on the path (no kernel on the path's device)", "H": "host on the path",
      "A": "cross-device hop latency", "L": "launch / back-to-back latency", "X": "unresolved"}
print(f"\n== critical path per step (device-0 gather_embed to gather_embed; {crit_steps} steps): "
      f"{ms(sum(crit_grp.values()), crit_steps):.2f} ms (step interval {step_ms[DEVS[0]]:.2f})")
R["critical_path"] = {"total": round(ms(sum(crit_grp.values()), crit_steps), 3), "groups": {}, "by_cause": {}, "by_phase": {}}
for g in "KCHALX":
    if not crit_grp[g]:
        continue
    print(f"   {GN[g]:60} {ms(crit_grp[g], crit_steps):7.2f}")
    R["critical_path"]["groups"][GN[g]] = round(ms(crit_grp[g], crit_steps), 3)
    for (gg, det), v in sorted(crit.items(), key=lambda x: -x[1]):
        if gg == g:
            R["critical_path"]["by_cause"][f"{g}: {det}"] = round(ms(v, crit_steps), 3)
            if ms(v, crit_steps) >= 0.02:
                extra = f"   ({crit_n[det]/crit_steps:5.1f}/step, {v/crit_n[det]/1e3:4.1f} us each)" if g == "A" and crit_n[det] else ""
                print(f"      {det[:57]:57} {ms(v, crit_steps):7.2f}{extra}")
R["critical_path"]["hop_counts_per_step"] = {k: round(v / crit_steps, 1) for k, v in crit_n.most_common()}
R["critical_path"]["kernels_by_phase_name"] = {f"{ph} | {n}": round(ms(v, crit_steps), 4) for (ph, n), v in crit_kname.most_common()}
R["critical_path"]["segment_then_waiter"] = {f"{a} -> {b}": round(ms(v, crit_steps), 4) for (a, b), v in crit_succ.most_common()}
print("   top on-path segments by the op that waited on them (segment -> waiter), ms per step")
for (a, b), v in crit_succ.most_common(TOP):
    print(f"      {a[:40]:40} -> {b[:34]:34} {ms(v, crit_steps):6.2f}")
print("   by phase of the segment (rows) x group (columns), ms per step")
print(f"      {'':24}" + "".join(f"{g:>7}" for g in "KCHAL"))
for ph in sorted({p for p, g in crit_ph}, key=lambda p: -sum(crit_ph[(p, g)] for g in "KCHALX")):
    row = [ms(crit_ph[(ph, g)], crit_steps) for g in "KCHAL"]
    R["critical_path"]["by_phase"][ph] = {g: round(x, 3) for g, x in zip("KCHAL", row)}
    if sum(row) >= 0.05:
        print(f"      {ph:24}" + "".join(f"{x:7.2f}" for x in row))

if PAIRS:
    tot_b2b = sum(b2b.values())
    print(f"\n== on-path back-to-back gaps by (waiter phase, producer -> waiter, dependency, launch state): {ms(tot_b2b, crit_steps):.2f} ms per step")
    print(f"   {'phase':18} {'producer -> waiter':52} {'dependency':34} {'launch':22} {'ms/st':>6} {'n/st':>5} {'us':>5} {'api-late':>8} {'call us':>7} {'grid':>5}")
    R["b2b_pairs"] = []
    for key, v in b2b.most_common():
        if ms(v, crit_steps) < 0.01:
            continue
        L_ = b2b_lat[key]; n_ = len(L_)
        apil = sorted(x[1] for x in L_)[n_ // 2] / 1e3; call = sorted(x[3] for x in L_)[n_ // 2] / 1e3
        gq = sorted(x[2] for x in L_)[n_ // 2]
        print(f"   {key[0][:18]:18} {key[1][:52]:52} {key[2][:34]:34} {key[3][:22]:22} {ms(v, crit_steps):6.3f} {n_/crit_steps:5.1f} {v/n_/1e3:5.1f} {apil:8.1f} {call:7.1f} {gq:5d}")
        R["b2b_pairs"].append({"phase": key[0], "pair": key[1], "dependency": key[2], "launch": key[3],
                               "ms_per_step": round(ms(v, crit_steps), 4), "per_step": round(n_ / crit_steps, 2),
                               "mean_us": round(v / n_ / 1e3, 2), "p50_launch_api_end_after_dep_us": apil,
                               "p50_launch_call_us": call, "p50_producer_grid": gq})
    print(f"\n== per-GPU idle charged as back-to-back (ledger cause c), by (phase, producer -> waiter, stream, launch state); both devices summed")
    R["idle_b2b_pairs"] = []
    for key, v in idle_b2b.most_common(20):
        n_ = idle_b2b_n[key]
        print(f"   {key[0][:18]:18} {key[1][:46]:46} {key[2][:14]:14} {key[3]:8} {ms(v):6.3f} ms {n_/NSTEPS:5.1f}/st {v/n_/1e3:6.1f} us")
        R["idle_b2b_pairs"].append({"phase": key[0], "pair": key[1], "stream": key[2], "launch": key[3],
                                    "ms_per_step": round(ms(v), 4), "per_step": round(n_ / NSTEPS, 2), "mean_us": round(v / n_ / 1e3, 2)})
    print("\n== on-path host time by layer of the host instant (-1 pre, 40 tail) and cause, ms per step (>= 0.01)")
    R["crit_host_by_layer"] = {}
    for (l_, det), v in sorted(crit_host_layer.items(), key=lambda x: -x[1]):
        if ms(v, crit_steps) >= 0.01:
            print(f"   layer {l_ if l_ is not None else '-':>4}  {det[:50]:50} {ms(v, crit_steps):6.3f}")
            R["crit_host_by_layer"][f"{l_} | {det}"] = round(ms(v, crit_steps), 4)
    print("   by layer (owner attn / owner moe_entry / other), ms per step")
    for l_ in range(-1, 41):
        oa = ms(b2b_layer[("owner attn", l_)], crit_steps); om = ms(b2b_layer[("owner moe_entry", l_)], crit_steps)
        ot = ms(sum(v for (ph, ll), v in b2b_layer.items() if ll == l_ and ph not in ("owner attn", "owner moe_entry")), crit_steps)
        if oa + om + ot >= 0.005:
            print(f"      layer {l_:3d}  {oa:6.3f} {om:6.3f} {ot:6.3f}")
    # whole-step kernel time (not only on-path) by phase and name, per device: separates "a kernel got
    # slower" from "the critical path moved onto it"
    kt = collections.Counter(); kn = collections.Counter()
    lo2 = max(ge[d][0].start for d in DEVS); hi2 = min(ge[d][-1].start for d in DEVS)
    for o in ops:
        if o.kind == "kernel" and lo2 <= o.start < hi2:
            kt[(o.dev, _ph(o), o.name)] += o.end - o.start; kn[(o.dev, _ph(o), o.name)] += 1
    R["kernel_time_by_dev_phase_name"] = {f"dev{d} | {ph} | {n}": [round(ms(v), 4), round(kn[(d, ph, n)] / NSTEPS, 2)]
                                          for (d, ph, n), v in kt.most_common()}
    print("\n== kernel time per step (all kernels, not only on-path) for owner moe_entry, owner res_launch and the tail, by device")
    for (d, ph, n), v in kt.most_common():
        if ph in ("owner moe_entry", "owner res_launch", "tail", "peer tail", "owner tail", "peer res_launch") and ms(v) >= 0.01:
            print(f"   dev{d} {ph:18} {n[:40]:40} {ms(v):7.3f} ms  {kn[(d, ph, n)]/NSTEPS:6.1f}/step  {v/kn[(d, ph, n)]/1e3:7.1f} us")

# ---------------------------------------------------------------------------- MoE entry per layer
# Per (step, layer): when, after the owner's route_topk ends, the owner's shared expert ends, the
# route/x staging copies end, the host has launched each device's descriptor build, each device's
# build starts, and each device's own expert pass ends (rotate_output). "Start if staged early"
# estimates the build start had the staging copies been issued right after route_topk (before the
# shared expert): max(build launch end + 3 us, early staging end + 3 us) for the peer, and also
# >= shared-expert end for the owner (same stream). This sizes lever N1 in the idle report.
per = collections.defaultdict(lambda: collections.defaultdict(list))
lo_ = max(ge[d][0].start for d in DEVS); hi_ = min(ge[d][-1].start for d in DEVS)
for o in ops:
    if lo_ <= o.start < hi_:
        p_, l_, ph_ = op_ctx(o)
        if l_ is not None and 0 <= l_ <= 39:
            per[(bisect.bisect_right(host_step, o.L) - 1, l_)][(ph_, o.dev, o.kind)].append(o)
ME = collections.defaultdict(list)
for (st_, l_), dd in per.items():
    own = owner(l_); peer = other[own]
    topk = [o for o in dd[("moe_entry", own, "kernel")] if o.name == "route_topk_kernel"]
    stg = [o for o in dd[("moe_entry", own, "copy")] + dd[("moe_entry", peer, "copy")] if o.ckind == 10]
    if not topk or not stg:
        continue
    t0 = max(o.end for o in topk)
    sh_end = max([o.end for o in dd[("moe_entry", own, "kernel")] if o.start >= t0 - 1000 and o.name != "route_topk_kernel"], default=t0)
    stg_end = max(o.end for o in stg)
    bd = {}; ro = {}
    for dv in DEVS:
        ks_ = dd[("res_acquire", dv, "kernel")] + dd[("res_launch", dv, "kernel")]
        b_ = [o for o in ks_ if o.name.startswith("build_decode")]
        r_ = [o for o in ks_ if o.name == "rotate_output"]
        if b_: bd[dv] = min(b_, key=lambda o: o.start)
        if r_: ro[dv] = max(o.end for o in r_)
    if len(bd) < 2 or len(ro) < 2:
        continue
    early_stg = t0 + max(0, stg_end - sh_end)
    new_peer = max(bd[peer].Le + 3000, early_stg + 3000)
    new_own = max(bd[own].Le + 3000, sh_end + 1500, early_stg + 1500)
    for k_, v_ in (("shared expert end", sh_end - t0), ("staging copies end", stg_end - t0),
                   ("owner build launched (API end)", bd[own].Le - t0), ("peer build launched (API end)", bd[peer].Le - t0),
                   ("owner build start", bd[own].start - t0), ("peer build start", bd[peer].start - t0),
                   ("owner start gain if staged early", max(0, bd[own].start - new_own)),
                   ("peer start gain if staged early", max(0, bd[peer].start - new_peer)),
                   ("peer pass end - owner pass end", ro[peer] - ro[own])):
        ME[k_].append(v_)
if ME:
    nl = len(ME["shared expert end"])
    print(f"\n== MoE entry per layer, us after the owner's route_topk ends ({nl} layer passes; ms per step = sum / steps)")
    R["moe_entry"] = {}
    for k_, v_ in ME.items():
        v2 = sorted(v_)
        print(f"   {k_:40} mean {sum(v_)/len(v_)/1e3:7.1f}  p50 {v2[len(v2)//2]/1e3:7.1f}  sum {ms(sum(v_)):6.2f} ms/step")
        R["moe_entry"][k_] = {"mean_us": round(sum(v_) / len(v_) / 1e3, 1), "p50_us": round(v2[len(v2) // 2] / 1e3, 1), "ms_per_step": round(ms(sum(v_)), 3)}
    imb = ME["peer pass end - owner pass end"]
    pos = sum(x for x in imb if x > 0); neg = -sum(x for x in imb if x < 0)
    print(f"   own expert passes: peer ends later in {sum(1 for x in imb if x > 0)/nl:.0%} of layers; owner waits for the later peer "
          f"{ms(pos):.2f} ms/step, peer later than owner otherwise {ms(neg):.2f} ms/step")
    R["moe_entry"]["owner_waits_for_later_peer_ms"] = round(ms(pos), 3); R["moe_entry"]["owner_later_ms"] = round(ms(neg), 3)

# ---------------------------------------------------------------------------- validation block
print("\n== validation against the published definitions")
K_all = [o for o in ops if o.kind == "kernel"]
w0 = min(o.start for o in K_all); w1 = max(o.end for o in K_all); nst = max(len(ge[d]) for d in DEVS)
span = w1 - w0
a_, b_ = busy[DEVS[0]], busy[DEVS[-1]]
def tot(u): return sum(e - s for s, e in u)
def inter(a, b):
    i = j = 0; out = []
    while i < len(a) and j < len(b):
        s = max(a[i][0], b[j][0]); e = min(a[i][1], b[j][1])
        if s < e: out.append([s, e])
        if a[i][1] < b[j][1]: i += 1
        else: j += 1
    return out
bth = tot(inter(a_, b_)); either = tot(merge(a_ + b_))
fam = {"step_ms": span / 1e6 / nst, "both": ms(bth, nst), f"dev{DEVS[0]}_alone": ms(tot(a_) - bth, nst),
       f"dev{DEVS[-1]}_alone": ms(tot(b_) - bth, nst), "neither": ms(span - either, nst),
       f"dev{DEVS[0]}_idle": ms(span - tot(a_), nst), f"dev{DEVS[-1]}_idle": ms(span - tot(b_), nst)}
print("   nsys_families.py window (whole capture / gather_embed count): " + ", ".join(f"{k} {v:.2f}" for k, v in fam.items()))
# res_wait and owner idle inside it (nsys_wait_split.py definitions)
rw = [(s, e) for s, e, t in nv if t == "res_wait"]
topk = sorted((o.end, o.dev) for o in K_all if o.name == "route_topk_kernel"); topk_e = [x[0] for x in topk]
rw_tot = 0; own_idle = 0; own_idle_split = collections.Counter()
for ws, we in rw:
    i = bisect.bisect_left(topk_e, ws)
    if i >= len(topk):
        continue
    j = i
    while j + 1 < len(topk) and topk_e[j + 1] <= we + 50_000:
        j += 1
    od = topk[j][1]; rw_tot += we - ws
    # ledger causes for the owner inside [ws, we)
    v, s = SI[od]; k = max(0, bisect.bisect_right(s, ws) - 1)
    while k < len(v) and v[k][0] < we:
        a2, b2 = max(v[k][0], ws), min(v[k][1], we)
        if b2 > a2:
            own_idle += b2 - a2; own_idle_split[v[k][3]] += b2 - a2
        k += 1
print(f"   res_wait host range {ms(rw_tot, nst):.2f} ms/step ({len(rw)/nst:.1f}/step); owner idle inside it {ms(own_idle, nst):.2f} ms/step (ledger causes):")
for k2, v2 in own_idle_split.most_common(8):
    print(f"      {k2[:60]:60} {ms(v2, nst):6.2f}")
def q_(f):
    return leg_lag[min(len(leg_lag) - 1, int(f * len(leg_lag)))] / 1e3
if leg_lag:
    print(f"   legacy-stream implicit dependency binding {len(leg_lag)/NSTEPS:.1f} kernels per step; start lag after the copy: "
          f"p10 {q_(.1):.1f} / p50 {q_(.5):.1f} / p90 {q_(.9):.1f} us (tight lag = the implicit dependency is real)")
R["validation_legacy_lag_us"] = [round(q_(f), 2) for f in (.1, .5, .9)] if leg_lag else None
R["validation"] = {"families": fam, "res_wait_ms": ms(rw_tot, nst), "owner_idle_in_res_wait": ms(own_idle, nst),
                   "owner_idle_in_res_wait_split": {k: round(ms(v, nst), 3) for k, v in own_idle_split.most_common()}}
R["ledger_idle_check"] = {str(d): {"ledger": round(ms(idle_tot[d]), 3),
                                   "window_minus_busy": round(ms((ge[d][-1].start - ge[d][0].start) - covered(d, ge[d][0].start, ge[d][-1].start)), 3)} for d in DEVS}
print("   ledger closure (sum of attributed idle vs step window minus kernel-busy, ms/step): " +
      ", ".join(f"dev{d} {R['ledger_idle_check'][str(d)]['ledger']:.2f} vs {R['ledger_idle_check'][str(d)]['window_minus_busy']:.2f}" for d in DEVS))

if JSON_OUT:
    with open(JSON_OUT, "w") as f:
        json.dump(R, f, indent=1, default=str)
if CSV_OUT:
    agg = collections.Counter()
    for d in DEVS:
        for s, e, cat, det, l, ph, role, via, st in segs[d]:
            agg[(st, d, l, role, ph, cat, det, via)] += e - s
    with open(CSV_OUT, "w") as f:
        f.write("step,device,layer,role,phase,category,cause,via,idle_us\n")
        for (st, d, l, role, ph, cat, det, via), v in sorted(agg.items(), key=lambda x: (x[0][0], x[0][1], x[0][2] if x[0][2] is not None else -9)):
            f.write(f"{st},{d},{l},{role},{ph},{cat},\"{det}\",\"{via}\",{v/1e3:.1f}\n")
