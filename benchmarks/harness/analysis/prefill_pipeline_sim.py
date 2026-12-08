#!/usr/bin/env python3
"""Timeline simulator for scheduling the six-client cold prime's prompt chunks (CPU only, no GPU).

usage:
  prefill_pipeline_sim.py extract <out.json.gz> <timing.server.log.gz> <capture.sqlite>:<capture.server.log.gz> ...
  prefill_pipeline_sim.py simulate <templates.json.gz> [--json out.json] [--quick]

`extract` turns r78 nsys light captures (`-t cuda,nvtx`, `DS4_PREFILL_TIMING=1`) into per-chunk task templates and
stores them together with the 204 chunk times of an untraced prime (`DS4_PREFILL_TIMING=1` log, the last 204
`prefill-timing` lines). The output holds no secrets (no API key, no prompts): kernel busy segments per GPU, P2P copy
segments per direction, exposed host<->device / device-local copies per GPU, all in ms relative to the chunk start.

`simulate` replays the prime under several schedules on four exclusive resources (GPU 0, GPU 1, P2P link 0->1, P2P
link 1->0; plus each GPU's own PCIe link for exposed host copies):

  rr            today: strict round robin, one chunk at a time (calibration: must reproduce the measured span);
  stage2        the layer-20 two-stage pipeline: chunk i+1 starts when chunk i reaches its layer-20 hand-off, so
                chunk i's layer >= 20 work overlaps chunk i+1's layers 0-19;
  lanes2        two chunks of two different sessions in flight, both owned by GPU 0 for layers 0-19 (the session
                state stays where it is today); a lane takes the next round-robin chunk when its chunk completes;
  lanes2-swap   as lanes2 but the second lane's chunks are owned by GPU 1 (resources mirrored): each GPU is the owner
                of one chunk and the peer of the other. Needs per-session homes for prompts (see the design doc);
  fcfs          arrival order: one session at a time (vLLM's order), wall and first-token times, with and without
                the head-parallel penalty while finished sessions decode;
  fcfs-lanes2   arrival order with two sessions prefilling at once on lanes2.

  prefill_pipeline_sim.py policies [--json out.json]
  prefill_pipeline_sim.py fixture tests/prompt_order_fixture.json

`policies` (no input file; the chunk-time table below is the r78 prime's per-position median) is a step-level model
of `Model::step_batch` under the `DS4_PROMPT_ORDER` policies (rr, arrival, arrival:N, arrival:short=T[:burst=K]).
`pick()` mirrors `prompt_order::Scheduler` line for line (the shared fixture `tests/prompt_order_fixture.json` is
checked by both the Rust and the Python tests). Workloads: the six-client 404k prime, the r80 starvation probe
(cold 196k at t = 0, cold 4.8k at t = 4 s), agents (one cold 404k while five agents send short turns on restored
histories) and a stream of short prompts behind a cold 196k (the burst bound). See
docs/prompt-order-v2-2026-12-08.md.

Task dependencies inside a chunk come from the measured timeline: a task depends on the previous task of its own
resource (stream order) and, when its resource sat idle before it (gap > GAP_MS), on the latest task of any other
resource that ended before it started (what it was waiting for), with the measured latency kept. A single chunk
replayed alone therefore reproduces its measured timeline exactly. Two variants bracket the truth:
  loose   the rule above (misses dependencies that never showed up as an idle gap: optimistic);
  strict  in addition, every task waits for all tasks of the chunk that ended before it started (a barrier at
          every state change of the measured timeline: pessimistic, approximately the fork-join of the measured
          phases).
Chunks between the three captures (52k / 218k / 381k positions) use the nearest captured chunk scaled to the
untraced chunk time at that position. Kernels of two chunks on one GPU are serialised (the prompt kernels fill the
GPU); copies share a link exclusively per direction.
"""
import bisect, gzip, heapq, json, re, sqlite3, sys
from datetime import datetime, timezone

GAP_MS = 0.02      # an idle gap longer than this means the resource waited for something
MERGE_MS = 0.004   # kernels closer than this are merged into one busy segment
EPS_MS = 0.002
RES = ["g0", "g1", "l01", "l10", "h0", "h1"]
SWAP = {"g0": "g1", "g1": "g0", "l01": "l10", "l10": "l01", "h0": "h1", "h1": "h0"}


# ---------------------------------------------------------------------------------------------------- extract

def _ts(s):
    m = re.match(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)\.?(\d*)Z", s)
    sec = int(datetime.strptime(m.group(1), "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc).timestamp())
    return sec * 1_000_000_000 + int((m.group(2) + "000000000")[:9])


def log_chunks(path):
    """All `prefill-timing` lines: dict(pos, rows, skip, total_ms, end_utc_ns)."""
    out = []
    for line in gzip.open(path, "rt", errors="replace") if path.endswith(".gz") else open(path):
        if "prefill-timing pos=" not in line:
            continue
        stamp, _, rest = line.partition(" ")
        kv = dict(re.findall(r"(\w+)=([\w.]+)", rest))
        out.append(dict(pos=int(kv["pos"]), rows=int(kv["rows"]), skip=kv.get("skip_decoder") == "true",
                        total_ms=float(kv["total_ms"]), end=_ts(stamp)))
    return out


def union(iv, merge=0):
    iv = sorted(iv)
    out = []
    for s, e in iv:
        if out and s <= out[-1][1] + merge:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def minus(a, b):
    out = []
    j = 0
    for s, e in a:
        cur = s
        while j < len(b) and b[j][1] <= cur:
            j += 1
        k = j
        while k < len(b) and b[k][0] < e:
            if b[k][0] > cur:
                out.append([cur, b[k][0]])
            cur = max(cur, b[k][1])
            k += 1
        if cur < e:
            out.append([cur, e])
    return out


def extract(out_path, timing_log, captures):
    prime = log_chunks(timing_log)[-204:]
    rows = sum(c["rows"] for c in prime)
    if len(prime) != 204 or rows != 2_424_000:
        sys.exit(f"{timing_log}: expected the last 204 chunk lines to be the prime (got {len(prime)}, {rows} rows)")
    chunks = []
    for c in prime:
        chunks.append(dict(pos=c["pos"], rows=c["rows"], skip=c["skip"], total_ms=c["total_ms"],
                           start_s=(c["end"] - c["total_ms"] * 1e6 - (prime[0]["end"] - prime[0]["total_ms"] * 1e6)) / 1e9))
    templates = []
    for spec in captures:
        db_path, log_path = spec.split(":")
        db = sqlite3.connect(db_path)
        sess = db.execute("select utcEpochNs from TARGET_INFO_SESSION_START_TIME").fetchone()[0]
        k0, k1 = db.execute("select min(start), max(end) from CUPTI_ACTIVITY_KIND_KERNEL").fetchone()
        sync_names = {i for i, v in db.execute("select id, value from StringIds")
                      if re.match(r"cuda(Event|Stream|Device)Synchronize|cudaMemcpy_v", v)}
        launch_names = {i for i, v in db.execute("select id, value from StringIds") if v.startswith("cudaLaunch")}
        engine = db.execute("select globalTid from CUPTI_ACTIVITY_KIND_RUNTIME group by globalTid "
                            "order by count(*) desc limit 1").fetchone()[0]  # the inference thread
        for c in log_chunks(log_path):
            end = c["end"] - sess
            A, B = end - int(c["total_ms"] * 1e6), end
            if A < k0 or B > k1:
                continue
            ms = lambda t: (t - A) / 1e6
            busy = {0: [], 1: []}
            for s, e, d in db.execute("select start, end, deviceId from CUPTI_ACTIVITY_KIND_KERNEL "
                                      "where end > ? and start < ?", (A, B)):
                busy[d].append((ms(max(s, A)), ms(min(e, B))))
            busy = {d: union(v, MERGE_MS) for d, v in busy.items()}
            anyk = union(busy[0] + busy[1])
            p2p = {"l01": [], "l10": []}
            other = {"h0": [], "h1": []}
            for s, e, ck, sd, dd, dev, sk, dk in db.execute(
                    "select start, end, copyKind, srcDeviceId, dstDeviceId, deviceId, srcKind, dstKind "
                    "from CUPTI_ACTIVITY_KIND_MEMCPY where end > ? and start < ?", (A, B)):
                iv = (ms(max(s, A)), ms(min(e, B)))
                host_side = sk in (0, 1) or dk in (0, 1)  # pageable / pinned host memory (CUPTI mislabels some as PtoP)
                if ck == 10 and not host_side:
                    p2p["l01" if sd == 0 else "l10"].append(iv)
                else:
                    other[f"h{dev}"].append(iv)
            tasks = []
            for d in (0, 1):
                tasks += [(f"g{d}", s, e) for s, e in busy[d]]
            for r, iv in p2p.items():
                tasks += [(r, s, e) for s, e in union(iv)]
            for r, iv in other.items():
                tasks += [(r, s, e) for s, e in minus(union(iv), anyk)]  # only the exposed part matters
            tasks.sort(key=lambda t: (t[1], t[2]))
            # the layer-20 hand-off: the largest 0->1 P2P copy in the last 15 % of the chunk
            hand = [(s, e) for r, s, e in tasks if r == "l01" and s > 0.85 * c["total_ms"] and e - s > 4.0]
            handoff = hand[0][0] if hand else None
            # host: engine-thread time not blocked in a synchronising call
            blocked = launch = 0.0
            for s, e, nid in db.execute("select start, end, nameId from CUPTI_ACTIVITY_KIND_RUNTIME "
                                        "where end > ? and start < ? and globalTid = ?", (A, B, engine)):
                dur = (min(e, B) - max(s, A)) / 1e6
                if nid in sync_names:
                    blocked += dur
                elif nid in launch_names:
                    launch += dur
            templates.append(dict(capture=db_path.split("/")[-1], pos=c["pos"], rows=c["rows"], skip=c["skip"],
                                  wall_ms=c["total_ms"], handoff_ms=handoff,
                                  host_blocked_ms=round(blocked, 2), host_launch_ms=round(launch, 2),
                                  tasks=[[r, round(s, 4), round(e, 4)] for r, s, e in tasks]))
    json.dump(dict(chunks=chunks, templates=templates), gzip.open(out_path, "wt"))
    print(f"{out_path}: {len(chunks)} prime chunks, {len(templates)} templates "
          f"({sum(len(t['tasks']) for t in templates)} tasks)")


# ---------------------------------------------------------------------------------------------------- model

class Template:
    """One measured chunk: tasks (resource, start, end) and their dependencies (index, latency)."""

    def __init__(self, t, strict):
        self.pos, self.rows, self.skip, self.wall = t["pos"], t["rows"], t["skip"], t["wall_ms"]
        self.handoff = t["handoff_ms"]
        self.host_busy = t["wall_ms"] - t["host_blocked_ms"]
        tasks = [(r, s, e) for r, s, e in t["tasks"] if e > s]
        self.res = [r for r, _, _ in tasks]
        self.dur = [e - s for _, s, e in tasks]
        self.start = [s for _, s, _ in tasks]
        self.end = [e for _, _, e in tasks]
        n = len(tasks)
        last = {}            # resource -> index of its latest task
        latest_done = {}     # resource -> index of the latest task ended by now
        by_end = sorted(range(n), key=lambda i: self.end[i])
        k = 0
        deps = []
        for i, (r, s, e) in enumerate(tasks):
            while k < n and self.end[by_end[k]] <= s:
                j = by_end[k]
                if j < i:  # always true: j ended by s, so it started before i
                    rr = self.res[j]
                    if rr not in latest_done or self.end[j] > self.end[latest_done[rr]]:
                        latest_done[rr] = j
                k += 1
            p = last.get(r)
            gap = s - self.end[p] if p is not None else s
            if strict:
                # a barrier at every measured state change: wait for every resource's latest finished task
                cands = list(latest_done.values())
            else:
                cands = []
                if p is None or gap > GAP_MS:
                    other = [j for rr, j in latest_done.items() if rr != r]
                    if other:
                        x = max(other, key=lambda j: self.end[j])
                        if p is None or self.end[x] > self.end[p]:
                            cands = [x]
                if p is not None and p not in cands:
                    cands.append(p)
            if cands:
                top = max(cands, key=lambda j: self.end[j])
                d = [(j, s - self.end[j] if j == top else 0.0) for j in cands]
            else:
                d = [(None, s)]
            deps.append([(j, lat) for j, lat in d])
            last[r] = i
        self.deps = deps
        self.tail = self.wall - max(self.end)          # host time after the last GPU task
        self.handoff_idx = None
        if self.handoff is not None:
            self.handoff_idx = min((i for i in range(n) if self.start[i] >= self.handoff - EPS_MS),
                                   default=None)
        self.busy = {r: sum(self.dur[i] for i in range(n) if self.res[i] == r) for r in RES}


class Instance:
    __slots__ = ("tpl", "scale", "lane", "swap", "remaining", "ndeps", "ready", "fin", "t0", "done", "session",
                 "idx", "release_idx", "released", "order")


def run(plan, lanes, policy="fifo", release="complete", gaps=None, pairs=False, inorder=False, units=1, skew=0.0):
    """Discrete-event list scheduling.

    plan: list of (session, chunk_index_in_session, template, scale, swap_flag_for_lane_fn)
    lanes: number of chunks in flight; a lane takes the next eligible chunk of `plan` (its session's previous chunk
    complete, no other in-flight chunk of the same session). release='handoff': the next chunk may start when the
    previous one starts its layer-20 hand-off (stage2). pairs=True: a scheduler step carries `lanes` chunks that
    start together, and the next step starts when all of them completed (one issuing thread, step-synchronous, as
    `forward_layers_lanes` runs decode lanes today). inorder=True (with pairs): one in-order queue per GPU and link,
    as when both lanes issue to the same legacy stream: per resource the tasks run in a fixed order, layer by layer
    (layer = 1/20 of the chunk's time up to the hand-off), lane A's layer before lane B's, and a task that is not
    ready blocks everything queued behind it (the 2026-11-30 `DS4_PIPELINE_PREFILL` structure). units: issue units
    per layer (1 = whole layers; 4 / 8 = the layer split into phases issued alternately), skew: lane B's offset in
    units. Returns (span_ms, per-chunk finish times, resource busy).
    """
    now = 0.0
    heaps = {r: [] for r in RES}      # (prio, ready, seq, inst, task)
    free_at = {r: 0.0 for r in RES}
    events = []                        # (time, seq, inst, task)
    seq = 0
    pending = list(range(len(plan)))
    session_done = {}                  # session -> chunks completed
    inflight = []
    finish = [None] * len(plan)
    order_counter = [0]
    busy_total = {r: 0.0 for r in RES}

    def push_ready(inst, i, t):
        nonlocal seq
        r = inst.tpl.res[i]
        if inst.swap:
            r = SWAP[r]
        prio = (t, inst.order) if policy == "fifo" else (inst.order, t)
        seq += 1
        heapq.heappush(heaps[r], (prio, t, seq, inst, i))

    def start_chunk(k, t):
        sess, ci, tpl, scale, swap = plan[k]
        inst = Instance()
        inst.tpl, inst.scale, inst.swap, inst.session, inst.idx = tpl, scale, swap, sess, k
        n = len(tpl.dur)
        inst.ndeps = [len(d) for d in tpl.deps]
        inst.ready = [t] * n
        inst.fin = [None] * n
        inst.t0 = t
        inst.remaining = n
        inst.released = False
        inst.order = order_counter[0]
        order_counter[0] += 1
        for i, d in enumerate(tpl.deps):
            for j, lat in d:
                if j is None:
                    inst.ready[i] = max(inst.ready[i], t + lat * scale)
                    inst.ndeps[i] -= 1
            if inst.ndeps[i] == 0:
                push_ready(inst, i, inst.ready[i])
        inflight.append(inst)
        return inst

    # reverse dependency lists per template (cached)
    for tpl in {id(p[2]): p[2] for p in plan}.values():
        if not hasattr(tpl, "rdeps"):
            rd = [[] for _ in tpl.dur]
            for i, d in enumerate(tpl.deps):
                for j, lat in d:
                    if j is not None:
                        rd[j].append((i, lat))
            tpl.rdeps = rd

    def try_admit(t):
        admitted = 0
        if pairs and inflight:
            return 0
        while len([x for x in inflight if not x.released]) < lanes and pending:
            busy_sessions = {x.session for x in inflight}
            pick = None
            for k in pending:
                sess, ci = plan[k][0], plan[k][1]
                if sess in busy_sessions:
                    continue
                if session_done.get(sess, 0) != ci:
                    continue
                pick = k
                break
            if pick is None:
                return admitted
            pending.remove(pick)
            gap = gaps[pick] if gaps else 0.0
            start_chunk(pick, t + gap)
            admitted += 1
        return admitted

    queues = {r: [] for r in RES}
    qptr = {r: 0 for r in RES}

    def build_queues():
        if not inorder:
            return
        for r in RES:
            queues[r] = []
            qptr[r] = 0
        for inst in inflight:
            tpl = inst.tpl
            cut = tpl.handoff if tpl.handoff else tpl.wall
            for i in range(len(tpl.dur)):
                r = tpl.res[i]
                if inst.swap:
                    r = SWAP[r]
                layer = int(20 * units * min(1.0, tpl.start[i] / cut) + (skew if inst.order % 2 else 0.0))
                queues[r].append(((layer, inst.order, tpl.start[i]), inst, i))
        for r in RES:
            queues[r].sort(key=lambda x: x[0])

    try_admit(0.0)
    build_queues()
    while inflight:
        # dispatch on every free resource
        wake = None
        for r in RES:
            if free_at[r] > now + 1e-12:
                continue
            if inorder:
                q = queues[r]
                if qptr[r] >= len(q):
                    continue
                _, inst, i = q[qptr[r]]
                if inst.ndeps[i] > 0:
                    continue
                if inst.ready[i] > now + 1e-12:
                    wake = inst.ready[i] if wake is None else min(wake, inst.ready[i])
                    continue
                qptr[r] += 1
                d = inst.tpl.dur[i] * inst.scale
                free_at[r] = now + d
                busy_total[r] += d
                seq += 1
                heapq.heappush(events, (now + d, seq, inst, i))
                continue
            h = heaps[r]
            if not h:
                continue
            # choose the best task already ready; heaps are keyed by priority, so look at the ready ones
            best = None
            stash = []
            while h:
                item = heapq.heappop(h)
                if item[1] <= now + 1e-12:
                    best = item
                    break
                stash.append(item)
            for it in stash:
                heapq.heappush(h, it)
            if best is None:
                tmin = min(it[1] for it in h)
                wake = tmin if wake is None else min(wake, tmin)
                continue
            _, _, _, inst, i = best
            d = inst.tpl.dur[i] * inst.scale
            free_at[r] = now + d
            busy_total[r] += d
            seq += 1
            heapq.heappush(events, (now + d, seq, inst, i))
        nxt = events[0][0] if events else None
        if wake is not None and (nxt is None or wake < nxt):
            nxt = wake
        if nxt is None:
            raise RuntimeError("deadlock")
        now = max(now, nxt)
        while events and events[0][0] <= now + 1e-12:
            t, _, inst, i = heapq.heappop(events)
            inst.fin[i] = t
            inst.remaining -= 1
            tpl = inst.tpl
            for j, lat in tpl.rdeps[i]:
                inst.ready[j] = max(inst.ready[j], t + lat * inst.scale)
                inst.ndeps[j] -= 1
                if inst.ndeps[j] == 0:
                    push_ready(inst, j, inst.ready[j])
            if release == "handoff" and not inst.released and tpl.handoff_idx is not None and i + 1 >= tpl.handoff_idx \
                    and all(inst.fin[k] is not None for k in range(tpl.handoff_idx)):
                inst.released = True
                try_admit(t)
            if inst.remaining == 0:
                inflight.remove(inst)
                fin = t + tpl.tail * inst.scale
                finish[inst.idx] = fin
                session_done[inst.session] = session_done.get(inst.session, 0) + 1
                if try_admit(fin) and inorder:
                    build_queues()
    return max(finish), finish, busy_total


# ---------------------------------------------------------------------------------------------------- schedules

def build(data, strict):
    tpls = [Template(t, strict) for t in data["templates"]]
    full = [t for t in tpls if t.rows == 12288]

    def nearest(c):
        same = [t for t in tpls if t.rows == c["rows"] and t.skip == c["skip"]] or \
               [t for t in tpls if t.rows == c["rows"]] or full
        return min(same, key=lambda t: abs(t.pos - c["pos"]))
    return tpls, nearest


def prime_plan(data, nearest, order, swap_lane=False):
    """order: 'rr' (round robin by chunk index) or 'fcfs' (session-major). Sessions are reconstructed from the
    measured round-robin order: the k-th chunk at a given position belongs to session k."""
    chunks = data["chunks"]
    seen = {}
    rows = []
    for c in chunks:
        k = seen.get(c["pos"], 0)
        seen[c["pos"]] = k + 1
        rows.append((k, c))
    per = {}
    for s, c in rows:
        per.setdefault(s, []).append(c)
    for s in per:
        per[s].sort(key=lambda c: c["pos"])
    plan = []
    if order == "rr":
        idx = {s: 0 for s in per}
        for s, c in rows:
            ci = idx[s]
            idx[s] += 1
            tpl = nearest(c)
            plan.append([s, ci, tpl, c["total_ms"] / tpl.wall, False])
    else:
        for s in sorted(per):
            for ci, c in enumerate(per[s]):
                tpl = nearest(c)
                plan.append([s, ci, tpl, c["total_ms"] / tpl.wall, False])
    if swap_lane:
        for p in plan:
            p[4] = p[0] % 2 == 1   # odd sessions are owned by GPU 1 (per-session prompt home)
    return [tuple(p) for p in plan], per


def checkpoint_gap(pos):
    """Prefix-checkpoint store before the chunk that starts at a checkpoint (r78: linear in the stored length)."""
    pts = {12288: 7, 24576: 11, 49152: 20, 98304: 36, 196608: 63, 393216: 130, 403968: 150}
    return float(pts.get(pos, 0))


def simulate(path, out_json=None, quick=False):
    data = json.load(gzip.open(path, "rt"))
    chunks = data["chunks"]
    span_meas = chunks[-1]["start_s"] * 1e3 + chunks[-1]["total_ms"]
    sum_meas = sum(c["total_ms"] for c in chunks)
    print(f"measured prime (untraced, DS4_PREFILL_TIMING): {len(chunks)} chunks, chunk time {sum_meas / 1e3:.1f} s, "
          f"span {span_meas / 1e3:.1f} s")
    results = {}
    for mode in (("loose",) if quick else ("loose", "strict")):
        tpls, nearest = build(data, strict=mode == "strict")
        if mode == "loose":
            print("\ntemplates (captured chunks):")
            for t in tpls:
                ho = f"{t.wall - t.handoff:6.1f}" if t.handoff is not None else "     -"
                print(f"  {t.pos:7d} {t.rows:6d} skip={int(t.skip)} wall {t.wall:7.1f}  g0 {t.busy['g0']:6.1f}  "
                      f"g1 {t.busy['g1']:6.1f}  l01 {t.busy['l01']:5.1f}  l10 {t.busy['l10']:5.1f}  "
                      f"after hand-off {ho} ms  host busy {t.host_busy:6.1f}")
        rr_plan, per = prime_plan(data, nearest, "rr")
        pos_of = []
        for s, ci, tpl, sc, sw in rr_plan:
            pos_of.append(sorted(per[s], key=lambda c: c["pos"])[ci]["pos"])
        gap = [checkpoint_gap(p) for p in pos_of]
        res = {}

        def report(name, span, finish, plan, busy):
            last = {}
            for k, (s, ci, tpl, sc, sw) in enumerate(plan):
                last[s] = max(last.get(s, 0), finish[k])
            ttft = sorted(last.values())
            res[name] = dict(span_s=round(span / 1e3, 2), first_tokens_s=[round(x / 1e3, 1) for x in ttft],
                             mean_first_token_s=round(sum(ttft) / len(ttft) / 1e3, 1),
                             busy_s={r: round(v / 1e3, 1) for r, v in busy.items()})
            print(f"  {mode:6s} {name:14s} span {span / 1e3:6.1f} s  first tokens "
                  f"{' '.join(f'{x / 1e3:5.1f}' for x in ttft)}  mean {sum(ttft) / len(ttft) / 1e3:5.1f} s  "
                  f"busy g0 {busy['g0'] / 1e3:5.1f} g1 {busy['g1'] / 1e3:5.1f} s")

        print(f"\nschedules ({mode} dependencies):")
        span, fin, busy = run(rr_plan, 1, gaps=gap)
        report("rr", span, fin, rr_plan, busy)
        span, fin, busy = run(rr_plan, 1, release="handoff", gaps=gap)
        report("stage2", span, fin, rr_plan, busy)
        for pol in ("fifo", "age"):
            span, fin, busy = run(rr_plan, 2, policy=pol, gaps=gap)
            report(f"lanes2-{pol}", span, fin, rr_plan, busy)
        span, fin, busy = run(rr_plan, 2, policy="age", gaps=gap, pairs=True)
        report("pairs2", span, fin, rr_plan, busy)
        span, fin, busy = run(rr_plan, 2, gaps=gap, pairs=True, inorder=True)
        report("pairs2-1stream", span, fin, rr_plan, busy)
        for units in (4, 8):
            span, fin, busy = run(rr_plan, 2, gaps=gap, pairs=True, inorder=True, units=units, skew=0.5)
            report(f"pairs2-1s-u{units}", span, fin, rr_plan, busy)
        sw_plan, _ = prime_plan(data, nearest, "rr", swap_lane=True)
        span, fin, busy = run(sw_plan, 2, policy="fifo", gaps=gap)
        report("lanes2-swap", span, fin, sw_plan, busy)
        span, fin, busy = run(sw_plan, 2, policy="age", gaps=gap, pairs=True)
        report("pairs2-swap", span, fin, sw_plan, busy)
        f_plan, per_f = prime_plan(data, nearest, "fcfs")
        fpos = []
        for s, ci, tpl, sc, sw in f_plan:
            fpos.append(per_f[s][ci]["pos"])
        fgap = [checkpoint_gap(p) for p in fpos]
        span, fin, busy = run(f_plan, 1, gaps=fgap)
        report("fcfs-ideal", span, fin, f_plan, busy)
        span, fin, busy = run(f_plan, 2, policy="age", gaps=fgap)
        report("fcfs-lanes2", span, fin, f_plan, busy)
        span, fin, busy = run(f_plan, 2, policy="age", gaps=fgap, pairs=True)
        report("fcfs-pairs2", span, fin, f_plan, busy)
        results[mode] = res
    # arrival order with decode interference (analytic, from the measured chunk times; no overlap involved)
    print("\narrival order with decoding sessions (head-parallel prompt attention is off while any session decodes):")
    per = {}
    seen = {}
    for c in chunks:
        k = seen.get(c["pos"], 0)
        seen[c["pos"]] = k + 1
        per.setdefault(k, []).append(c)
    fc = {}
    # decode_steps: steps a finished session decodes (128 tokens took 0.8 s at ~45 ms per C6 step = ~18 steps);
    # hp_penalty: chunk slow-down with head-parallel attention off (ledger round 21: +17-23 %); step_ms: the decode
    # group's time per step. "-hp" rows keep head-parallel on for the prompt chunk of a mixed step.
    for label, decode_steps, hp_penalty, step_ms in (("fcfs-128tok", 18, 0.20, 30.0), ("fcfs-128tok-lo", 18, 0.17, 20.0),
                                                     ("fcfs-longout", 10 ** 9, 0.20, 30.0),
                                                     ("fcfs-128tok-hp", 18, 0.0, 30.0),
                                                     ("fcfs-longout-hp", 10 ** 9, 0.0, 30.0)):
        t = 0.0
        done = []
        remaining_decode = []
        for s in sorted(per):
            for c in sorted(per[s], key=lambda c: c["pos"]):
                active = sum(1 for r in remaining_decode if r > 0)
                ms = c["total_ms"] * (1 + hp_penalty if active else 1) + checkpoint_gap(c["pos"])
                if active:
                    ms += step_ms
                    remaining_decode = [r - 1 for r in remaining_decode]
                t += ms
            done.append(t)
            remaining_decode.append(decode_steps)
        fc[label] = dict(span_s=round(t / 1e3, 1), first_tokens_s=[round(x / 1e3, 1) for x in done],
                         mean_first_token_s=round(sum(done) / len(done) / 1e3, 1))
        print(f"  {label:16s} span {t / 1e3:6.1f} s  first tokens {' '.join(f'{x / 1e3:5.1f}' for x in done)}  "
              f"mean {sum(done) / len(done) / 1e3:5.1f} s")
    results["fcfs_decode"] = fc
    if out_json:
        json.dump(results, open(out_json, "w"), indent=1)


# ---------------------------------------------------------------------------------------------- policies
# Step-level model of `Model::step_batch` under DS4_PROMPT_ORDER (CPU only, deterministic).

CHUNK = 12288
PREFIX_BLOCK = 64
# r78 prime (DS4_PREFILL_TIMING, untraced): median full-chunk ms by start position.
FULL_MS = {0: 938, 12288: 936, 24576: 874, 36864: 942, 49152: 900, 61440: 893, 73728: 909, 86016: 973, 98304: 930,
           110592: 944, 122880: 953, 135168: 950, 147456: 959, 159744: 970, 172032: 976, 184320: 1052, 196608: 996,
           208896: 1007, 221184: 1015, 233472: 1025, 245760: 1038, 258048: 1042, 270336: 1059, 282624: 1061,
           294912: 1075, 307200: 1080, 319488: 1093, 331776: 1099, 344064: 1114, 356352: 1121, 368640: 1126,
           380928: 1213}
CHUNK_FIXED_MS = 70.0      # a 32-57-row tail chunk (r78 prime / r80 MR, MA)
STORE_MS_PER_TOKEN = 150.0 / 403968   # prefix store before a checkpoint chunk (r78: 150 ms at 404k, linear)
MIXED_CHUNK_MS = 20.0      # r80: +19.7 ms host time per full chunk in a step that also decodes (head-parallel on)
RR_MIXED_FACTOR = 1.45     # r80 MR: rr turns head-parallel off in mixed steps (1.30-1.55 s against ~0.95 s)
DECODE_BASE_MS, DECODE_PER_SESSION_MS = 14.3, 4.4   # C1 18.7 ms, C6 forward 40.7 ms per step
TOKENS_PER_STEP = 2.5      # greedy agentic decode with DSpark (r79 C1: ~330 tok/s at 18.7 ms ~ 6; prompts vary)
SHORT_DEFAULT, BURST_DEFAULT = 16384, 2


def full_ms(pos):
    keys = sorted(FULL_MS)
    i = max(0, bisect.bisect_right(keys, pos) - 1)
    return FULL_MS[keys[i]] if pos <= keys[-1] else FULL_MS[keys[-1]] * (1 + (pos - keys[-1]) / 2e6)


def chunk_ms(pos, rows):
    return CHUNK_FIXED_MS + rows / CHUNK * (full_ms(pos) - CHUNK_FIXED_MS)


def checkpoints(prompt, chunk=CHUNK):
    """`model.rs` `checkpoints()`."""
    last_compute = (prompt - 1) // chunk * chunk
    last_prefix = (prompt - 1) // PREFIX_BLOCK * PREFIX_BLOCK
    last = min(last_compute, last_prefix)
    points, boundary = [], chunk
    while boundary < last:
        if boundary >= 256 and boundary % PREFIX_BLOCK == 0:
            points.append(boundary)
        boundary *= 2
    if last_compute > 0 and last_compute % PREFIX_BLOCK == 0 and (not points or points[-1] != last_compute):
        points.append(last_compute)
    if last_prefix > 0 and (not points or points[-1] != last_prefix):
        points.append(last_prefix)
    return sorted(set(points))


def parse_order(text):
    """`prompt_order::Order::parse`: ('rr',) or ('arrival', guard, short, burst)."""
    text = (text or "").strip()
    if text in ("", "rr"):
        return ("rr",)
    parts = text.split(":")
    if parts[0] != "arrival":
        raise ValueError(text)
    guard = short = burst = None
    for part in parts[1:]:
        if part.isdigit() and guard is None and int(part) >= 1:
            guard = int(part)
        elif part == "short" and short is None:
            short = SHORT_DEFAULT
        elif part.startswith("short=") and short is None and part[6:].isdigit() and int(part[6:]) >= 1:
            short = int(part[6:])
        elif part.startswith("burst=") and burst is None and part[6:].isdigit() and int(part[6:]) >= 1:
            burst = int(part[6:])
        else:
            raise ValueError(text)
    if burst is not None and short is None:
        raise ValueError(text)
    if short is not None and burst is None:
        burst = BURST_DEFAULT
    return ("arrival", guard, short, burst)


class Picker:
    """`prompt_order::Scheduler::select_candidates` (one lane)."""

    def __init__(self, order):
        self.order = order
        self.last = None
        self.streak = 0
        self.short_run = 0

    def note(self, key):
        if self.last == key:
            self.streak += 1
        else:
            self.last, self.streak = key, 1

    def pick(self, cands):
        """cands: list of None or (arrival, remaining) per slot. Returns None (rr) or the picked slot (or -1).

        `short`: the short candidate (remaining <= short) with the fewest remaining tokens (then the earliest
        arrival) runs first. Burst bound: a short pick that passes over an earlier arrival counts; after `burst`
        such picks in a row the next chunk follows the plain arrival rule over all candidates (the earliest arrival,
        or the second-earliest when the `N` guard yields), which resets the count. So the oldest waiting prompt, long
        or a long one whose tail has become short, runs at least one chunk in every `burst + 1`."""
        if self.order[0] == "rr":
            return None
        _, guard, short, burst = self.order
        if short is not None:
            best = earliest = None
            for slot, c in enumerate(cands):
                if c is None:
                    continue
                if earliest is None or c[0] < earliest:
                    earliest = c[0]
                if c[1] <= short and (best is None or (c[1], c[0]) < (best[0], best[1])):
                    best = (c[1], c[0], slot)
            if best is not None:
                if best[1] == earliest:
                    self.short_run = 0
                    self.note(best[1])
                    return best[2]
                if self.short_run < burst:
                    self.short_run += 1
                    self.note(best[1])
                    return best[2]
            self.short_run = 0
        first = second = None
        for slot, c in enumerate(cands):
            if c is None:
                continue
            if first is None or c[0] < first[0]:
                second, first = first, (c[0], slot)
            elif second is None or c[0] < second[0]:
                second = (c[0], slot)
        if first is None:
            return -1
        pick = second if (second is not None and guard is not None and self.last == first[0]
                          and self.streak >= guard) else first
        self.note(pick[0])
        return pick[1]


def run_policy(order_text, requests, rr_mixed_factor=RR_MIXED_FACTOR, mixed_ms=MIXED_CHUNK_MS, events=None):
    """requests: list of dicts {t (arrival s), prompt, restored, out (tokens), name}; `on_done(req, t)` may append
    follow-up turns (returned by a callable in req['next'], optional). Returns per-request results."""
    order = parse_order(order_text)
    picker = Picker(order)
    pending = sorted(requests, key=lambda r: r["t"])
    for i, r in enumerate(pending):
        r.setdefault("seq", i)
    live, done, t, key = [], [], 0.0, 0
    while pending or live:
        while pending and pending[0]["t"] <= t + 1e-12:
            r = pending.pop(0)
            pts = checkpoints(r["prompt"])
            live.append(dict(req=r, key=key, pos=r.get("restored", 0), points=pts,
                             nxt=bisect.bisect_right(pts, r.get("restored", 0)),
                             steps=max(1, -(-r["out"] // TOKENS_PER_STEP) if r["out"] else 0), first=None))
            key += 1
        prefilling = [s for s in live if s["pos"] < s["req"]["prompt"]]
        decoding = [s for s in live if s["pos"] >= s["req"]["prompt"]]
        if not prefilling and not decoding:
            t = pending[0]["t"]
            continue
        cands = [(s["key"], s["req"]["prompt"] - s["pos"]) if s in prefilling else None for s in live]
        picked = picker.pick(cands)
        run = prefilling if picked is None else ([live[picked]] if picked >= 0 else [])
        step = 0.0
        for s in run:
            pos, prompt = s["pos"], s["req"]["prompt"]
            point = s["points"][s["nxt"]] if s["nxt"] < len(s["points"]) else None
            if point == pos:
                step += pos * STORE_MS_PER_TOKEN
                if events is not None:
                    events.append(("store", s["key"], pos))
                s["nxt"] += 1
                point = s["points"][s["nxt"]] if s["nxt"] < len(s["points"]) else None
            rows = min(CHUNK, prompt - pos)
            if point is not None and point > pos:
                rows = min(rows, point - pos)
            ms = chunk_ms(pos, rows)
            if decoding:
                ms = ms * rr_mixed_factor if picked is None else ms + mixed_ms
            step += ms
            s["pos"] += rows
        if decoding:
            step += DECODE_BASE_MS + DECODE_PER_SESSION_MS * len(decoding)
        t += step / 1e3
        for s in decoding:
            s["steps"] -= 1
        for s in run:
            if s["pos"] >= s["req"]["prompt"]:
                s["first"] = t
                if events is not None:
                    stored = [p for p in s["points"] if p <= s["pos"]]
                    events.append(("prompt_end", s["key"], stored[-1] if stored else None))
        if events is not None and not any(s["pos"] < s["req"]["prompt"] for s in live):
            events.append(("burst_end", None, None))
        finished = [s for s in live if s["pos"] >= s["req"]["prompt"] and s["steps"] <= 0 and s["first"] is not None
                    and s not in run]
        for s in finished:
            live.remove(s)
            r = s["req"]
            done.append(dict(name=r.get("name", ""), kind=r.get("kind", ""), arrive=r["t"],
                             ttft=s["first"] - r["t"], first=s["first"], end=t, prompt=r["prompt"],
                             remaining=r["prompt"] - r.get("restored", 0)))
            nxt = r.get("next")
            if nxt:
                follow = nxt(r, t)
                if follow:
                    bisect.insort(pending, follow, key=lambda q: (q["t"], q["seq"]))
    return done


def wl_prime(out=128):
    return [dict(t=0.0, prompt=404000, out=out, name=f"p{i}", kind="long", seq=i) for i in range(6)]


def wl_probe():
    return [dict(t=0.0, prompt=195743, out=16, name="long", kind="long", seq=0),
            dict(t=4.0, prompt=4793, out=16, name="short", kind="short", seq=1)]


def wl_agents(horizon_s=420.0, seed=7):
    """One agent cold-starts a 404k history at t = 0; five agents run turns on restored histories (120k-380k, the
    new suffix 1.5k-9k tokens, 300-900 output tokens, 2-8 s of tool time between turns) until `horizon_s`."""
    import random
    rng = random.Random(seed)
    reqs = [dict(t=0.0, prompt=404000, out=256, name="cold", kind="long", seq=0)]
    seq = [1]

    def turn(agent, t, history):
        suffix = rng.randint(1500, 9000)
        r = dict(t=t, prompt=history + suffix, restored=history // PREFIX_BLOCK * PREFIX_BLOCK,
                 out=rng.randint(300, 900), name=f"a{agent}", kind="short", seq=seq[0], agent=agent)
        seq[0] += 1

        def follow(req, end):
            nt = end + rng.uniform(2.0, 8.0)
            return turn(agent, nt, req["prompt"] + req["out"]) if nt < horizon_s else None
        r["next"] = follow
        return r
    for a in range(5):
        reqs.append(turn(a, rng.uniform(0.0, 6.0), rng.randint(120_000, 380_000)))
    return reqs


def wl_stream(period_s=0.6, count=60):
    """A cold 196k prompt at t = 0 and a cold 4.8k prompt every `period_s` (a burst of short work)."""
    reqs = [dict(t=0.0, prompt=195743, out=16, name="long", kind="long", seq=0)]
    for i in range(count):
        reqs.append(dict(t=1.0 + i * period_s, prompt=4793, out=16, name=f"s{i}", kind="short", seq=i + 1))
    return reqs


def snapshot_bytes(pos):
    """`attention_snapshot.rs` `payload_size` (+ the DSpark sidecar, 3 stages x 128 rows x 512 x 2 B)."""
    window = 16 + 40 * min(pos, 127) * 512 * 2
    sources = sum((pos // r) * (584 + 132) + 2 * (pos % r) * 512 * 4 for r in (2, 2, 2, 1))
    return window + sources + 16 + 3 * 128 * 512 * 2


def ram_tier(events, ram_mib=6144, pin=False, pin_share=0.75):
    """Replay store events through the RAM prefix tier (`PrefixCache::remember`: FIFO-LRU by insertion) with or
    without pending pins (pin the final checkpoint at prompt end, released at the burst end or when the pinned
    bytes would exceed `pin_share` of the tier). Returns the sessions whose final checkpoint is in RAM afterwards."""
    limit = ram_mib << 20
    ram, pins, finals = [], [], {}
    used = lambda: sum(b for _, b in ram)

    def remember(key, size):
        if size > limit:
            return
        while used() + size > limit:
            victim = next((i for i, (k, _) in enumerate(ram) if k not in pins), None)
            if victim is None:
                return
            ram.pop(victim)
        ram.append((key, size))
    for kind, sess, pos in events:
        if kind == "store":
            remember((sess, pos), snapshot_bytes(pos))
        elif kind == "prompt_end" and pos is not None:
            finals[sess] = (sess, pos)
            if pin and any(k == (sess, pos) for k, _ in ram):
                size = snapshot_bytes(pos)
                while pins and sum(snapshot_bytes(k[1]) for k in pins) + size > pin_share * limit:
                    pins.pop(0)
                pins.append((sess, pos))
        elif kind == "burst_end" and pins:
            for key in pins:
                i = next(i for i, (k, _) in enumerate(ram) if k == key)
                ram.append(ram.pop(i))
            pins.clear()
    keys = {k for k, _ in ram}
    return sorted(s for s, key in finals.items() if key in keys)


POLICIES = ["rr", "arrival", "arrival:4", "arrival:short=16384:burst=1", "arrival:short=16384",
            "arrival:short=16384:burst=4", "arrival:short=16384:burst=1000000", "arrival:4:short=16384"]


def summarize(done):
    mean = lambda xs: round(sum(xs) / len(xs), 2) if xs else None
    short = [d["ttft"] for d in done if d["kind"] == "short"]
    long_ = [d for d in done if d["kind"] == "long"]
    return dict(n_short=len(short), short_ttft_mean_s=mean(short),
                short_ttft_max_s=round(max(short), 2) if short else None,
                long_ttft_s=[round(d["ttft"], 1) for d in sorted(long_, key=lambda d: d["first"])],
                long_ttft_mean_s=mean([d["ttft"] for d in long_]),
                wall_s=round(max(d["first"] for d in done), 1))


def policies(out_json=None, quiet=False):
    results = {}
    for wl_name, make in (("prime6", wl_prime), ("probe", wl_probe), ("agents", wl_agents), ("stream", wl_stream)):
        results[wl_name] = {}
        if not quiet:
            print(f"\n{wl_name}:")
        for pol in POLICIES:
            r = summarize(run_policy(pol, make()))
            results[wl_name][pol] = r
            if not quiet:
                lt = r["long_ttft_s"]
                print(f"  {pol:34s} short TTFT mean {r['short_ttft_mean_s']!s:>6} max {r['short_ttft_max_s']!s:>6} "
                      f"(n={r['n_short']:3d})  long TTFT mean {r['long_ttft_mean_s']!s:>7} "
                      f"[{' '.join(f'{x:.1f}' for x in lt[:6])}]  wall {r['wall_s']}")
    results["ram_tier_prime6"] = {}
    if not quiet:
        print("\nRAM prefix tier (6 GiB) after the six-client 404k cold wave: sessions whose final checkpoint is in RAM")
    for pol in ("rr", "arrival", "arrival:short=16384"):
        events = []
        run_policy(pol, wl_prime(), events=events)
        for pin in (False, True):
            kept = ram_tier(events, pin=pin)
            results["ram_tier_prime6"][f"{pol}{' +pin' if pin else ''}"] = kept
            if not quiet:
                print(f"  {pol:22s} {'pins' if pin else 'no pins':8s} {len(kept)}/6 {kept}")
    if out_json:
        json.dump(results, open(out_json, "w"), indent=1)
    return results


FIXTURE_ORDERS = ["rr", "arrival", "arrival:2", "arrival:short=16384", "arrival:short=16384:burst=1",
                  "arrival:3:short=8192:burst=3", "arrival:short=16384:burst=1000000"]


def fixture():
    """Pick sequences for `tests/prompt_order_fixture.json`: every `Picker.pick` of the probe, stream and agents
    workloads (first 60 steps each) under each order. The Rust test replays them through `Scheduler`."""
    cases = []
    for order in FIXTURE_ORDERS:
        for wl_name, make in (("probe", wl_probe), ("stream", wl_stream), ("agents", wl_agents)):
            steps = []
            orig = Picker.pick

            def pick(self, cands, steps=steps, orig=orig):
                r = orig(self, cands)
                if len(steps) < 60:
                    steps.append(dict(cands=[list(c) if c else None for c in cands], pick=r))
                return r
            Picker.pick = pick
            try:
                run_policy(order, make())
            finally:
                Picker.pick = orig
            cases.append(dict(order=order, workload=wl_name, steps=steps))
    return dict(note="generated by benchmarks/harness/analysis/prefill_pipeline_sim.py fixture; pick = slot, "
                     "null = round robin (every prefilling session), -1 = none", cases=cases)


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a or a[0] not in ("extract", "simulate", "policies", "fixture"):
        sys.exit(__doc__)
    if a[0] == "fixture":
        json.dump(fixture(), open(a[1], "w"), separators=(",", ":"))
    elif a[0] == "policies":
        policies(a[a.index("--json") + 1] if "--json" in a else None)
    elif a[0] == "extract":
        extract(a[1], a[2], a[3:])
    else:
        simulate(a[1], a[a.index("--json") + 1] if "--json" in a else None, "--quick" in a)
