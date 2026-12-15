#!/usr/bin/env python3
"""Retrieval-drafter premise study (REST-style): CPU replay of the app fixtures' own generated text.

Question: if the engine proposed draft tokens from a datastore of the model's own EARLIER output (look up the current
token suffix, propose the continuation found there), how many tokens would verification accept per step on planning
thinking, on top of the in-context lookup and the DSpark drafter that production already runs?

    uv run --with tokenizers==0.22.2 python tools/rest_sim.py tokenize --root RESULTS --out CACHE.json.gz
    python3 tools/rest_sim.py sim --cache CACHE.json.gz --out RESULT.json [--queries p-X:think,...]
    python3 tools/rest_sim.py report RESULT.json         # markdown tables (docs/notes/retrieval-drafter-*.md)

`tokenize` reads the per-request transcripts (`--transcripts` dirs of tools/app_build.py, `*-tr/` and
`transcripts-*/`, gitignored) listed in RUNS, splits every conversation into pieces (context = system, frozen
history, user turns, tool results; generated = the model's reasoning, visible content and tool-call arguments after
the frozen history) and tokenises each piece with the checkpoint tokenizer (chat-template tokens are not added).

`sim` builds, per query task and corpus variant, a hashed n-gram index (rolling 64-bit hashes at LEVELS, sorted
arrays + bisect, pure Python) over the corpus documents (one document per request: its generated tokens) and walks
every position of the query run's generated text:

  - retrieval (R): the longest suffix of the request's output so far that occurs in the corpus (levels 3..32,
    extended exactly to 64), the continuation of the matched occurrence (`long`: the occurrence with the longest
    exact match; `freq`: token-by-token majority vote over all occurrences at the matched level, REST's trie), up
    to 9 tokens; accepted = proposed tokens equal to the actual next tokens before the first mismatch (what greedy
    verification accepts; at T = 1 the realised-text match is the label `upper bound`);
  - in-context lookup (L), what production already does (WW_PROMPT_LOOKUP + WW_OUTPUT_LOOKUP, adaptive): a >= 16
    token match of the suffix anywhere earlier in the request's own context (prompt = all earlier messages including
    earlier reasoning, plus the output so far), width 16 / 64 / 128 by match length (src/prompt_lookup.rs).

Combination model (walk): at each step, L if it fires (production), else R if the rule fires (`oracle`: R would
accept >= 2; `match`: the match is >= n tokens, no oracle), else the DSpark drafter's mean accepted per step `d`;
`d` is calibrated so the walk without R reproduces the measured accepted per step of the query run.
"""
import argparse
import bisect
import gzip
import hashlib
import json
import os
import sys
from array import array
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import ww_env  # noqa: E402  (WW_MODEL_DIR default for the tokenizer)

LEVELS = (3, 4, 6, 8, 12, 16, 32)  # indexed suffix lengths; 32-token hits are extended exactly to EXTEND
EXTEND = 64
KMAX = 9
NS = (3, 4, 6, 8)
KS = (5, 9)
POLICIES = ("long", "freq")
CAND_CAP = 256  # occurrences considered at the matched level (evenly sampled when more)
CTX_MATCH = 16  # in-context lookup fires on a >= 16-token match (adaptive lookup with the drafter ready)
CTX_CHAIN = 32  # most recent in-context occurrences examined (engine: 32 four-gram chain entries)
CTX_EXTEND = 128
MASK = (1 << 64) - 1
BASE = 0x100000001B3

# (directory under the results root, session, arm, temperature). Task set comes from the transcript's task id.
RUNS = [
    ("app-baseline-20261209/app/transcripts-tr0", "B", "c1", 0),
    ("app-planning-20261210/app/transcripts-t1", "B2", "plan-t1", 1),
    ("app-planning-20261210/app/transcripts-t0-1", "B2", "plan-t0", 0),
    ("session-c-20261210/arms/g-X-tr", "C", "g-X", 0),
    ("session-c-20261210/arms/p1-C1-plan-tr", "C", "p1-C1-plan", 1),
    ("session-c-20261210/arms/p1-C1-def-tr", "C", "p1-C1-def", 1),
    ("session-c-20261210/arms-interrupted/g-C-tr", "C", "int-g-C", 0),
    ("session-c-20261210/arms-interrupted/g-X-tr", "C", "int-g-X", 0),
    ("session-c-20261210/arms2/p-C1-tr", "C", "p-C1", 1),
    ("session-c-20261210/arms2/p-C2-tr", "C", "p-C2", 1),
    ("session-c-20261210/arms2/p-X-tr", "C", "p-X", 1),
    ("session-c-20261210/arms2/p-G-tr", "C", "p-G", 0),
    ("session-c-20261210/arms2/d-C1-tr", "C", "d-C1", 1),
    ("session-c-20261210/arms2/d-C2-tr", "C", "d-C2", 1),
    ("session-c-20261210/arms2/d-X-tr", "C", "d-X", 1),
    ("session-c-20261210/arms2/d-G-tr", "C", "d-G", 0),
    ("session-c-20261210/arms2/p2-C-tr", "C", "p2-C", 1),
    ("session-c-20261210/arms2/p2-X-tr", "C", "p2-X", 1),
    ("session-c-20261210/arms2/p3-C-tr", "C", "p3-C", 1),
    ("session-c-20261210/arms2/p3-X-tr", "C", "p3-X", 1),
    ("session-c-20261210/arms2/p3-C2-tr", "C", "p3-C2", 1),
    ("session-c-20261210/arms-rel5/p-G-tr", "C", "rel5-p-G", 0),
    ("session-c-20261210/arms-rel5/p-C-tr", "C", "rel5-p-C", 1),
    ("session-c-20261210/arms-rel5/d-G-tr", "C", "rel5-d-G", 0),
    ("session-c-20261210/arms-rel7/p-G-tr", "C", "rel7-p-G", 0),
    ("session-c-20261210/arms-rel7/p-C-tr", "C", "rel7-p-C", 1),
    ("session-c-20261210/arms-rel7/d-G-tr", "C", "rel7-d-G", 0),
]

# Query runs: measured accepted per step (thinking segment, or all output) and the step time, from
# benchmarks/reports/session-c-20261210.md (arms2) and app-planning-20261210.md.
QUERIES = {
    "p-X:think": dict(run="p-X", kinds=("think",), acc=1.80, step_ms=17.6,
                      label="planning T=1, WW_SPEC_SAMPLING=1 (production), thinking"),
    "p-C1:think": dict(run="p-C1", kinds=("think",), acc=1.45, step_ms=16.7,
                       label="planning T=1, spec sampling off, thinking"),
    "p-G:think": dict(run="p-G", kinds=("think",), acc=2.28, step_ms=16.9, label="planning greedy, thinking"),
    "d-X:all": dict(run="d-X", kinds=("think", "visible"), acc=3.30, step_ms=19.6,
                    label="default T=1, WW_SPEC_SAMPLING=1, all output"),
    "d-X:think": dict(run="d-X", kinds=("think",), acc=1.69, step_ms=19.6, label="default T=1, thinking"),
    "d-G:all": dict(run="d-G", kinds=("think", "visible"), acc=3.10, step_ms=18.8, label="default greedy, all output"),
}
VARIANTS = ("cross", "otherset", "same-otherT", "same-all")
LOOKUP_MS = 0.3


# ---------------------------------------------------------------- transcripts

def split_transcript(doc, first_turn):
    """Pieces [kind, request, text] of one app_build transcript. kind: ctx (prompt side), think (reasoning_content),
    visible (content, tool-call name + arguments). Generated pieces are the assistant messages after the user turn
    that starts the task (everything before it is the system prompt and the frozen synthetic history)."""
    msgs = doc["messages"]
    start = next((i for i, m in enumerate(msgs) if m["role"] == "user" and isinstance(m.get("content"), str)
                  and m["content"].endswith(first_turn)), None)
    if start is None:
        raise ValueError(f"task start not found ({doc.get('task')})")
    pieces, req = [], -1
    for i, m in enumerate(msgs):
        gen = i > start and m["role"] == "assistant"
        if not gen:
            text = m.get("content") or ""
            if m.get("reasoning_content"):
                text = m["reasoning_content"] + "\n" + text
            for c in m.get("tool_calls") or []:
                text += "\n" + c["function"]["name"] + " " + c["function"]["arguments"]
            if text:
                pieces.append(["ctx", req, text])
            continue
        req += 1
        if m.get("reasoning_content"):
            pieces.append(["think", req, m["reasoning_content"]])
        if m.get("content"):
            pieces.append(["visible", req, m["content"]])
        for c in m.get("tool_calls") or []:
            pieces.append(["visible", req, c["function"]["name"] + " " + c["function"]["arguments"]])
    return pieces


def gen_hash(pieces):
    h = hashlib.sha256()
    for kind, req, text in pieces:
        if kind != "ctx":
            h.update(f"{kind}\0{req}\0".encode() + text.encode() + b"\0")
    return h.hexdigest()


def cmd_tokenize(args):
    import app_build  # task ids and first turns
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(args.tokenizer)
    cache = {}

    def ids(text):
        key = hashlib.sha1(text.encode()).hexdigest()
        if key not in cache:
            cache[key] = tok.encode(text, add_special_tokens=False).ids
        return cache[key]

    planning = set(app_build.PLANNING_IDS)
    runs = []
    for rel, session, arm, temp in RUNS:
        d = Path(args.root) / rel
        if not d.is_dir():
            print(f"skip (missing): {rel}", file=sys.stderr)
            continue
        for f in sorted(d.glob("*.json")):
            doc = json.load(open(f))
            task = doc["task"]
            pieces = split_transcript(doc, app_build.TASK_BY_ID[task]["turns"][0])
            runs.append(dict(dir=rel, session=session, arm=arm, T=temp, task=task,
                             set="planning" if task in planning else "default", file=f.name,
                             hash=gen_hash(pieces), pieces=[[k, r, ids(t)] for k, r, t in pieces]))
        print(f"{rel}: {len(list(d.glob('*.json')))} transcripts", file=sys.stderr)
    with gzip.open(args.out, "wt") as fh:
        json.dump(dict(tokenizer=args.tokenizer, runs=runs), fh)


# ---------------------------------------------------------------- index

def prefix_hashes(tokens):
    h, out = 0, [0]
    for t in tokens:
        h = (h * BASE + t + 1) & MASK
        out.append(h)
    return out


class Index:
    """Hashed n-gram index over documents (token lists). For each level L: the hashes of every L-gram that lies
    inside one document, sorted, with the position of the token after the n-gram (the continuation start)."""

    def __init__(self, docs, levels=LEVELS):
        self.levels = levels
        self.toks = array("I")
        self.doc_end = array("I")  # per token: the end (exclusive) of its document
        starts = []
        for d in docs:
            s = len(self.toks)
            self.toks.extend(d)
            self.doc_end.extend([s + len(d)] * len(d))
            starts.append((s, s + len(d)))
        H = prefix_hashes(self.toks)
        self.H = H
        self.pow = {L: pow(BASE, L, 1 << 64) for L in levels}
        self.keys, self.pos = {}, {}
        for L in levels:
            P = self.pow[L]
            ends = [e for s, t in starts for e in range(s + L, t + 1)]  # continuation start = n-gram end
            hs = [(H[e] - H[e - L] * P) & MASK for e in ends]
            order = sorted(range(len(ends)), key=hs.__getitem__)
            self.keys[L] = array("Q", (hs[i] for i in order))
            self.pos[L] = array("I", (ends[i] for i in order))

    def __len__(self):
        return len(self.toks)

    def lookup(self, qH, p, qtoks):
        """Longest indexed suffix of qtoks[:p] (qH = prefix hashes of qtoks). Returns (match_len, candidates):
        candidates = continuation starts of the occurrences at the matched level (exactly verified)."""
        for L in reversed(self.levels):
            if p < L:
                continue
            h = (qH[p] - qH[p - L] * self.pow[L]) & MASK
            keys = self.keys[L]
            lo = bisect.bisect_left(keys, h)
            if lo == len(keys) or keys[lo] != h:
                continue
            hi = bisect.bisect_right(keys, h, lo)
            cands = self.pos[L][lo:hi]
            if len(cands) > CAND_CAP:
                step = len(cands) / CAND_CAP
                cands = [cands[int(i * step)] for i in range(CAND_CAP)]
            want = qtoks[p - L:p]
            cands = [c for c in cands if self.toks[c - L:c].tolist() == want]
            if not cands:
                continue
            return L, list(cands)
        return 0, []

    def extend(self, cands, L, qtoks, p, limit):
        """Exact backward match length of each candidate (>= L), up to `limit`."""
        out = []
        for c in cands:
            m = L
            while m < limit and m < p and c - m - 1 >= 0 and self.toks[c - m - 1] == qtoks[p - m - 1] \
                    and self.doc_end[c - m - 1] == self.doc_end[c - 1]:
                m += 1
            out.append(m)
        return out

    def continuation(self, c, k):
        return self.toks[c:min(c + k, self.doc_end[c - 1])].tolist()

    def vote(self, cands, k):
        """REST's trie walk: the most frequent next token among the occurrences still agreeing, k times."""
        alive, out = list(cands), []
        for j in range(k):
            counts = {}
            for c in alive:
                q = c + j
                if q < self.doc_end[c - 1]:
                    counts[self.toks[q]] = counts.get(self.toks[q], 0) + 1
            if not counts:
                break
            best = max(counts.items(), key=lambda kv: (kv[1], -kv[0]))[0]
            out.append(best)
            alive = [c for c in alive if c + j < self.doc_end[c - 1] and self.toks[c + j] == best]
        return out


def accepted(proposal, actual):
    n = 0
    for a, b in zip(proposal, actual):
        if a != b:
            break
        n += 1
    return n


def retrieve(index, qH, qtoks, p, k=KMAX):
    """(match_len, accepted_long, accepted_freq) at position p of qtoks (proposal for qtoks[p:])."""
    L, cands = index.lookup(qH, p, qtoks)
    if not L:
        return 0, 0, 0
    lens = index.extend(cands, L, qtoks, p, EXTEND if L == index.levels[-1] else
                        index.levels[index.levels.index(L) + 1] - 1)
    m = max(lens)
    best = max(i for i, x in enumerate(lens) if x == m)  # latest occurrence among the longest
    actual = qtoks[p:p + k]
    a_long = accepted(index.continuation(cands[best], k), actual)
    a_freq = accepted(index.vote(cands, k), actual)
    return m, a_long, a_freq


class Context:
    """In-context lookup over one conversation stream S (prompt side + generated), production-like: a >= CTX_MATCH
    token match of S[:p]'s suffix earlier in S[:p], the CTX_CHAIN most recent occurrences, the longest exact
    match wins (cap CTX_EXTEND); proposal width 16 / 64 / 128 by match length (adaptive)."""

    def __init__(self, S):
        self.S = S
        H = prefix_hashes(S)
        P = pow(BASE, CTX_MATCH, 1 << 64)
        self.h = [None] * (len(S) + 1)
        self.occ = {}
        for e in range(CTX_MATCH, len(S) + 1):
            h = (H[e] - H[e - CTX_MATCH] * P) & MASK
            self.h[e] = h
            self.occ.setdefault(h, []).append(e)

    def accepted(self, p, kmax=None):
        """Accepted tokens of the in-context proposal at stream position p (None: no proposal)."""
        if p < CTX_MATCH or self.h[p] is None:
            return None
        lst = self.occ.get(self.h[p], [])
        i = bisect.bisect_left(lst, p)  # occurrences ending before p (continuation known)
        best = (0, 0)
        S = self.S
        for e in reversed(lst[max(0, i - CTX_CHAIN):i]):
            if S[e - CTX_MATCH:e] != S[p - CTX_MATCH:p]:
                continue
            m = CTX_MATCH
            while m < CTX_EXTEND and e - m - 1 >= 0 and S[e - m - 1] == S[p - m - 1]:
                m += 1
            if (m, e) > best:
                best = (m, e)
        m, e = best
        if not m:
            return None
        width = 16 if m < 32 else 64 if m < 64 else 128
        width = min(width, p - e)
        if kmax:
            width = min(width, kmax)
        return accepted(S[e:e + width], S[p:p + width])


# ---------------------------------------------------------------- simulation

def request_docs(run):
    """Generated tokens per request: {req: [tokens]} in piece order, plus the kind of every token."""
    docs, kinds = {}, {}
    for kind, req, ids in run["pieces"]:
        if kind == "ctx":
            continue
        docs.setdefault(req, []).extend(ids)
        kinds.setdefault(req, []).extend([kind] * len(ids))
    return docs, kinds


def corpus_runs(runs, query_run, task, variant):
    """Transcripts of a corpus variant for the query (run label, task). Every variant excludes the query run and
    any transcript whose generated text equals one of the query run's; duplicates are kept once."""
    qrun = [r for r in runs if r["arm"] == query_run]
    qhashes = {r["hash"] for r in qrun}
    qset = next(r["set"] for r in qrun if r["task"] == task)
    qT = qrun[0]["T"]
    frac = 1.0
    if "@" in variant:  # corpus-size scaling: a deterministic fraction of the transcripts (by content hash)
        variant, f = variant.split("@")
        frac = float(f)
    seen, out = set(), []
    for r in runs:
        if r["arm"] == query_run or r["hash"] in qhashes or r["hash"] in seen:
            continue
        if frac < 1 and int(hashlib.sha256(r["hash"].encode()).hexdigest()[:8], 16) / 2 ** 32 >= frac:
            continue
        same = r["task"] == task
        if variant == "cross":
            ok = not same
        elif variant == "otherset":
            ok = r["set"] != qset
        elif variant == "same-otherT":
            ok = not same or r["T"] != qT
        elif variant == "same-all":
            ok = True
        else:
            raise ValueError(variant)
        if ok:
            seen.add(r["hash"])
            out.append(r)
    return out


def simulate_task(index, run, kinds_wanted):
    """Per query position (generated tokens of the wanted kinds): dict(req, kind, m, al, af, ctx)."""
    S, offs = [], {}  # the conversation stream; stream offsets of each request's generated tokens
    for kind, req, ids in run["pieces"]:
        if kind != "ctx":
            offs.setdefault(req, []).extend(range(len(S), len(S) + len(ids)))
        S.extend(ids)
    ctx = Context(S)
    docs, kinds = request_docs(run)
    rows = []
    for req in sorted(docs):
        q = docs[req]
        qH = prefix_hashes(q)
        for p in range(len(q)):
            if kinds[req][p] not in kinds_wanted:
                continue
            m, al, af = retrieve(index, qH, q, p) if p else (0, 0, 0)
            c = ctx.accepted(offs[req][p])
            rows.append((req, kinds[req][p], m, al, af, -1 if c is None else c))
    return rows


def position_stats(rows, n, k, policy):
    col = 3 if policy == "long" else 4
    fired = [min(r[col], k) for r in rows if r[2] >= n]
    new = [min(r[col], k) for r in rows if r[2] >= n and r[5] < 0]
    dist = [0] * (k + 1)
    for a in fired:
        dist[a] += 1
    N = len(rows)
    return dict(positions=N, fire=len(fired) / N if N else 0.0,
                acc_fired=sum(fired) / len(fired) if fired else 0.0,
                acc_per_pos=sum(fired) / N if N else 0.0,
                fire_new=len(new) / N if N else 0.0, acc_new=sum(new) / len(new) if new else 0.0,
                ge2_share=sum(1 for a in fired if a >= 2) / N if N else 0.0,
                dist=[x / len(fired) if fired else 0.0 for x in dist])


def walk(segments, d, rule=None, k=KMAX, policy="long", n=4):
    """Steps over each segment (list of rows of one request's wanted tokens, in order). Returns
    (tokens, steps, retrieval_steps, ctx_steps). rule None: baseline (L else DSpark mean d)."""
    col = 3 if policy == "long" else 4
    tokens = steps = rsteps = csteps = 0
    for seg in segments:
        N = len(seg)
        p = 0.0
        while p < N - 1e-9:
            r = seg[int(p)]
            if r[5] >= 0:
                adv, csteps = r[5] + 1, csteps + 1
            elif rule is not None and r[2] >= n and (rule == "match" or min(r[col], k) >= 2):
                adv, rsteps = min(r[col], k) + 1, rsteps + 1
            else:
                adv = d + 1
            p += adv
            steps += 1
        tokens += N
    return tokens, steps, rsteps, csteps


def segments_of(rows):
    segs, cur, last = [], [], None
    for r in rows:
        if r[0] != last and cur:
            segs.append(cur)
            cur = []
        cur.append(r)
        last = r[0]
    if cur:
        segs.append(cur)
    return segs


def calibrate(segments, acc):
    """DSpark mean accepted per step d such that the baseline walk gives acc accepted per step overall."""
    target = acc + 1
    lo, hi = 0.0, float(KMAX)
    t, s, _, _ = walk(segments, lo)
    if t / s >= target:
        return lo, t / s - 1
    for _ in range(40):
        mid = (lo + hi) / 2
        t, s, _, _ = walk(segments, mid)
        if t / s < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2, None


def combined(segments, d, q, rule, n, k, policy, extra_ms=0.0):
    t0, s0, _, c0 = walk(segments, d)
    t1, s1, rs, cs = walk(segments, d, rule, k, policy, n)
    base = t0 / s0 / q["step_ms"]
    new = t1 / (s1 * (q["step_ms"] + LOOKUP_MS) + rs * extra_ms)
    return dict(tokens_per_step=round(t1 / s1, 4), base_tokens_per_step=round(t0 / s0, 4),
                r_step_share=round(rs / s1, 4), ctx_step_share=round(cs / s1, 4),
                tok_s=round(new * 1000, 2), base_tok_s=round(base * 1000, 2), gain=round(new / base - 1, 4))


def cmd_sim(args):
    with gzip.open(args.cache, "rt") as fh:
        runs = json.load(fh)["runs"]
    queries = args.queries.split(",") if args.queries else list(QUERIES)
    variants = args.variants.split(",") if args.variants else list(VARIANTS)
    result = dict(levels=LEVELS, cand_cap=CAND_CAP, ctx_match=CTX_MATCH, lookup_ms=LOOKUP_MS, runs=[
        dict(dir=r["dir"], arm=r["arm"], T=r["T"], task=r["task"], set=r["set"], hash=r["hash"][:12],
             gen_tokens=sum(len(x[2]) for x in r["pieces"] if x[0] != "ctx"),
             think_tokens=sum(len(x[2]) for x in r["pieces"] if x[0] == "think")) for r in runs], queries={})
    if os.path.exists(args.out):
        result["queries"] = json.load(open(args.out)).get("queries", {})
    for qname in queries:
        q = QUERIES[qname]
        qruns = [r for r in runs if r["arm"] == q["run"]]
        for variant in variants:
            key = f"{qname}/{variant}"
            if key in result["queries"]:
                continue
            rows, corpus_sizes = [], {}
            for run in qruns:
                cr = corpus_runs(runs, q["run"], run["task"], variant)
                docs = [d for r in cr for d in request_docs(r)[0].values()]
                index = Index(docs)
                corpus_sizes[run["task"]] = dict(tokens=len(index), transcripts=len(cr))
                rows += simulate_task(index, run, q["kinds"])
                print(f"{key} {run['task']}: corpus {len(index)} tokens / {len(cr)} transcripts, "
                      f"{len(rows)} positions", file=sys.stderr, flush=True)
            segs = segments_of(rows)
            d, over = calibrate(segs, q["acc"])
            entry = dict(query=q, corpus=corpus_sizes, positions=len(rows), dspark_d=round(d, 4),
                         ctx_fire=round(sum(1 for r in rows if r[5] >= 0) / len(rows), 4),
                         ctx_acc=round(sum(r[5] for r in rows if r[5] >= 0) /
                                       max(1, sum(1 for r in rows if r[5] >= 0)), 3),
                         calibration_overshoot=over, stats={}, combined={})
            for n in NS:
                for k in KS:
                    for pol in POLICIES:
                        tag = f"n{n}/k{k}/{pol}"
                        entry["stats"][tag] = {a: (round(b, 4) if isinstance(b, float) else
                                                   [round(x, 4) for x in b] if isinstance(b, list) else b)
                                               for a, b in position_stats(rows, n, k, pol).items()}
                        for rule in ("oracle", "match"):
                            entry["combined"][f"{tag}/{rule}"] = combined(segs, d, q, rule, n, k, pol)
                            entry["combined"][f"{tag}/{rule}/+1ms"] = combined(segs, d, q, rule, n, k, pol, 1.0)
            for n in (12, 16, 32):  # higher match thresholds for the no-oracle rule
                for pol in POLICIES:
                    entry["combined"][f"n{n}/k9/{pol}/match"] = combined(segs, d, q, "match", n, 9, pol)
                    entry["stats"][f"n{n}/k9/{pol}"] = {a: (round(b, 4) if isinstance(b, float) else
                                                            [round(x, 4) for x in b] if isinstance(b, list) else b)
                                                        for a, b in position_stats(rows, n, 9, pol).items()}
            result["queries"][key] = entry
            with open(args.out, "w") as fh:
                json.dump(result, fh, indent=1)


# ---------------------------------------------------------------- report

def cmd_report(args):
    res = json.load(open(args.result))
    out = []
    out.append("| Query | Corpus | corpus tokens (per task) | positions | in-context fire / acc | DSpark d |")
    out.append("|---|---|---|---:|---|---:|")
    for key, e in res["queries"].items():
        qn, var = key.split("/")
        sizes = sorted(v["tokens"] for v in e["corpus"].values())
        out.append(f"| {qn} | {var} | {sizes[0]:,}–{sizes[-1]:,} | {e['positions']:,} | "
                   f"{e['ctx_fire']:.1%} / {e['ctx_acc']:.2f} | {e['dspark_d']:.2f} |")
    out.append("")
    out.append("| Query | Corpus | n | k | policy | fire | acc when fired | acc per position | fire w/o in-context | "
               "share >= 2 | dist 0/1/2/3/4/5+ (fired) |")
    out.append("|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|")
    for key, e in res["queries"].items():
        qn, var = key.split("/")
        for tag, s in e["stats"].items():
            n, k, pol = tag.split("/")
            if args.brief and (k != "k9" or n not in ("n4", "n8")):
                continue
            dist = s["dist"]
            d = dist[:5] + [sum(dist[5:])]
            out.append(f"| {qn} | {var} | {n[1:]} | {k[1:]} | {pol} | {s['fire']:.1%} | {s['acc_fired']:.2f} | "
                       f"{s['acc_per_pos']:.2f} | {s['fire_new']:.1%} | {s['ge2_share']:.1%} | "
                       + "/".join(f"{x:.0%}" for x in d) + " |")
    out.append("")
    out.append("| Query | Corpus | setting | rule | R steps | tokens/step (base -> comb) | tok/s (base -> comb) | gain | "
               "gain +1 ms per R step |")
    out.append("|---|---|---|---|---:|---|---|---:|---:|")
    for key, e in res["queries"].items():
        qn, var = key.split("/")
        for tag, c in e["combined"].items():
            if tag.endswith("+1ms"):
                continue
            parts = tag.split("/")
            if args.brief and not (parts[1] == "k9" and parts[0] in ("n4", "n8", "n16")):
                continue
            slow = e["combined"].get(tag + "/+1ms")
            out.append(f"| {qn} | {var} | {'/'.join(parts[:3])} | {parts[3]} | {c['r_step_share']:.1%} | "
                       f"{c['base_tokens_per_step']:.2f} -> {c['tokens_per_step']:.2f} | "
                       f"{c['base_tok_s']:.1f} -> {c['tok_s']:.1f} | {c['gain']:+.1%} | "
                       + (f"{slow['gain']:+.1%}" if slow else "–") + " |")
    print("\n".join(out))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tokenize")
    t.add_argument("--root", default=str(REPO / "benchmarks" / "results" / "agents"))
    t.add_argument("--tokenizer", default=os.path.join(ww_env.get("WW_MODEL_DIR", "/mnt/models/dsv41-flash-1214-exl3"),
                                                       "tokenizer.json"))
    t.add_argument("--out", required=True)
    s = sub.add_parser("sim")
    s.add_argument("--cache", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--queries", default="")
    s.add_argument("--variants", default="")
    r = sub.add_parser("report")
    r.add_argument("result")
    r.add_argument("--brief", action="store_true")
    args = ap.parse_args(argv)
    {"tokenize": cmd_tokenize, "sim": cmd_sim, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
