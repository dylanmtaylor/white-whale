#!/usr/bin/env python3
"""Session L analysis helpers.

an.py hashes RUN.jsonl...                 per-task sha256[:12], decode steps (batch - prefill steps), requests
an.py steps LOG.engine.log.gz...          prefill-timing buckets (medians) + cold counters and rho, per log set
an.py sessions A.jsonl B.jsonl            paired chain: per-session sum TTFT A, B, delta; per-class mean delta
an.py classes RUN.jsonl...                per-class TTFT mean / median (n)
an.py qmtc RUN.engine.log.gz              per-prompt engine prefill (sum of step total_ms), steps per prompt
"""
import gzip
import json
import re
import statistics as st
import sys

FIELD = re.compile(r"(\w+)=([-0-9.]+)")


def op(p):
    return gzip.open(p, "rt", errors="replace") if p.endswith(".gz") else open(p, errors="replace")


def tasks(path):
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if "rows" in r and "task" in r:
            yield r


def hashes(paths):
    for p in paths:
        print(p)
        for t in tasks(p):
            rows = t["rows"]
            dec = sum((r.get("batch_steps") or 0) - (r.get("prefill_steps") or 0) for r in rows)
            print(f"  {t['task']:28s} sha {str(t.get('sha256'))[:12]} requests {len(rows)} decode_steps {dec}")


def step_lines(paths):
    for p in paths:
        for line in op(p):
            if "prefill-timing pos=" not in line:
                continue
            yield {k: float(v) for k, v in FIELD.findall(line.split("prefill-timing", 1)[1])}


BUCKETS = [(1, 127), (128, 128), (129, 384), (385, 640), (641, 1000), (1001, 1100), (1101, 4096), (4097, 12288)]


def steps(paths):
    lines = list(step_lines(paths))
    print(f"{len(lines)} prefill-timing lines")
    print("rows      n  rows_med total_ms moe_ms  attn_ms  cold_cache cold_host host_res  rho")
    for lo, hi in BUCKETS + [(128, 1024)]:
        s = [l for l in lines if lo <= l.get("rows", 0) <= hi]
        if not s:
            continue
        cc = sum(l.get("cold_from_cache", 0) for l in s)
        ch = sum(l.get("cold_from_host", l.get("cold_hits_x1000_ms", 0)) for l in s)
        hr = sum(l.get("cold_host_resident", 0) for l in s)
        rho = cc / (cc + ch) if cc else (hr / ch if ch else 0)
        med = lambda k: st.median(l.get(k, 0) for l in s)
        tag = "NARROW " if (lo, hi) == (128, 1024) else ""
        print(f"{tag}{lo}-{hi:<6} {len(s):4d} {med('rows'):8.0f} {med('total_ms'):8.1f} {med('moe_ms'):6.1f} "
              f"{med('attention_ms'):7.1f} {cc/len(s):10.1f} {ch/len(s):9.1f} {hr/len(s):8.1f}  {rho:.3f}")


def session_sums(path):
    out = {}
    for t in tasks(path):
        out[t["task"]] = t["rows"]
    return out


def sessions(a, b):
    A, B = session_sums(a), session_sums(b)
    print(f"{'session':28s} {'n':>3s} {'sumA':>7s} {'sumB':>7s} {'dS':>7s}  sha_equal")
    tot = []
    by = {}
    for task in A:
        ra, rb = A[task], B.get(task, [])
        n = min(len(ra), len(rb))
        sa = sum(r["ttft_s"] for r in ra[:n])
        sb = sum(r["ttft_s"] for r in rb[:n])
        eq = sum(1 for x, y in zip(ra, rb) if x.get("sha256") == y.get("sha256"))
        print(f"{task:28s} {n:3d} {sa:7.3f} {sb:7.3f} {sb - sa:+7.3f}  {eq}/{n}")
        tot.append((sa, sb))
        for x, y in zip(ra, rb):
            by.setdefault(x.get("class"), []).append(y["ttft_s"] - x["ttft_s"])
    sa = sum(x for x, _ in tot)
    sb = sum(y for _, y in tot)
    print(f"{'TOTAL':28s}     {sa:7.3f} {sb:7.3f} {sb - sa:+7.3f}  mean dS {(sb - sa) / len(tot):+.3f}")
    for c, d in sorted(by.items(), key=lambda kv: str(kv[0])):
        print(f"  class {c}: n {len(d)} mean delta {st.mean(d):+.3f} s")


def classes(paths):
    by = {}
    for p in paths:
        for t in tasks(p):
            for r in t["rows"]:
                by.setdefault(r.get("class"), []).append(r["ttft_s"])
    allv = [v for vs in by.values() for v in vs]
    for c, v in sorted(by.items(), key=lambda kv: str(kv[0])) + [("all", allv)]:
        v = sorted(v)
        p90 = v[min(len(v) - 1, int(0.9 * len(v)))]
        print(f"  {str(c):6s} n {len(v):3d} mean {st.mean(v):.3f} median {st.median(v):.3f} p90 {p90:.3f}")


def qmtc(paths):
    for p in paths:
        prompts = {}
        order = []
        for l in step_lines([p]):
            key = (l.get("prompt"),)
            if l.get("pos", 0) == 0:
                order.append([l])
            elif order:
                order[-1].append(l)
        tot = [sum(s.get("total_ms", 0) for s in g) / 1000 for g in order]
        print(p, "prompts", len(order), "steps", [len(g) for g in order],
              "prefill s", [round(x, 3) for x in tot], "mean", round(st.mean(tot), 3) if tot else None)


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    {"hashes": hashes, "steps": steps, "classes": classes, "qmtc": qmtc}.get(cmd, lambda a: sessions(*a))(args)
