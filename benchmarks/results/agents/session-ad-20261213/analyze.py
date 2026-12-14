#!/usr/bin/env python3
"""Session Y read-outs per arm (plan context-restore-bracket.md, Round 2; session AB adds the round-3 counters and the C6 A1 check). Usage: analyze.py ARM...
Per arm: pass-2 / P3a / P3b last TTFT and per-client TTFTs, restores by tier (and async) inside each pass window,
pass-2 prime prepare_ms / restore_disk_ms / restore_wait_ms (/metrics requests[]), the prefix_restore_async block,
identity (pass-2 wave and prime hashes = pass 1, prompt_tokens), essay wave tok/s and C6 median decode tok/s."""
import json, re, sys
from datetime import datetime
from pathlib import Path

S = Path(__file__).resolve().parent


def loadj(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def window(runs, tag):
    t = {}
    for line in open(runs / "runs.log"):
        m = re.match(r"(\S+) (start|end) (\S+)", line)
        if m and m.group(3) == tag:
            t[m.group(2)] = datetime.fromisoformat(m.group(1)).timestamp()
    return t.get("start"), t.get("end")


def tier_lines(runs, lo, hi):
    out = []
    for line in open(runs / "restores.log"):
        m = re.match(r"(\S+)Z prefix tier=(\w+) tokens=(\d+)(.*)", line)
        if not m:
            continue
        ts = datetime.fromisoformat(m.group(1)[:26] + "+00:00").timestamp()
        if lo <= ts <= hi:
            out.append((m.group(2), int(m.group(3)), "async" in m.group(4), m.group(4).strip()))
    return out


def arm(name):
    runs = S / name / "runs"
    e = runs / "essays"
    r = {"arm": name}
    p1 = loadj(e / f"{name}-400k.jsonl")
    p2 = loadj(e / f"{name}-400k2.jsonl")
    for tag, rows in (("p2", p2), ("p3a", loadj(e / f"{name}-p3a.jsonl")), ("p3b", loadj(e / f"{name}-p3b.jsonl"))):
        prime = rows[0]
        r[f"{tag}_last_ttft"] = max(prime["ttft_s"])
        r[f"{tag}_ttfts"] = prime["ttft_s"]
        lo, hi = window(runs, {"p2": "400k2"}.get(tag, tag))
        tl = tier_lines(runs, lo, lo + prime["seconds"] + 1.0)  # the prime's restores
        r[f"{tag}_ram"] = sum(1 for t in tl if t[0] == "ram" and t[1] > 399000)
        r[f"{tag}_disk"] = sum(1 for t in tl if t[0] == "disk" and t[1] > 399000)
        r[f"{tag}_async"] = sum(1 for t in tl if t[2])
    # identity: pass-2 outputs (prime + waves) equal pass 1, per client; prompt tokens
    def hashes(rows):
        return [[(o.get("content_sha256"), o.get("reasoning_sha256")) for o in row.get("outputs", [])] for row in rows]
    r["identity_p2_eq_p1"] = hashes(p1) == hashes(p2)
    r["prompt_tokens_p1"] = p1[0].get("prompt_tokens")
    r["prompt_tokens_eq"] = p1[0].get("prompt_tokens") == p2[0].get("prompt_tokens")
    r["waves_tok_s_p1"] = [row.get("aggregate_tok_s") for row in p1[1:]]
    r["waves_tok_s_p2"] = [row.get("aggregate_tok_s") for row in p2[1:]]
    m = json.load(open(runs / "metrics-400k2-after.json"))
    lo, hi = window(runs, "400k2")
    rows = [q for q in m.get("requests") or [] if q.get("started_at", 0) / 1e3 >= lo - 1 and q.get("prompt_tokens", 0) > 399000]
    rows = sorted(rows, key=lambda q: q["started_at"])[:6]
    r["p2_prepare_ms"] = [round(q.get("prepare_ms", 0)) for q in rows]
    r["p2_restore_disk_ms"] = [q.get("restore_disk_ms") and round(q["restore_disk_ms"]) for q in rows]
    r["p2_restore_wait_ms"] = [q.get("restore_wait_ms") and round(q["restore_wait_ms"]) for q in rows]
    r["prefix_restore_async"] = m.get("prefix_restore_async")
    # round 3 (session AB): the direct-read and queue-pin counters after pass 2 and at the end (after the C6 guard)
    r["prefix_restore_direct_p2"] = m.get("prefix_restore_direct")
    r["prefix_queue_pin_p2"] = m.get("prefix_queue_pin")
    me = json.load(open(runs / "metrics-c6-after.json"))
    r["prefix_restore_direct_end"] = me.get("prefix_restore_direct")
    r["prefix_queue_pin_end"] = me.get("prefix_queue_pin")
    r["prefix_restore_async_end"] = me.get("prefix_restore_async")
    m3 = json.load(open(runs / "metrics-p3b-after.json"))
    rows3 = sorted([q for q in m3.get("requests") or [] if q.get("prompt_tokens", 0) > 399000], key=lambda q: q["started_at"])[-6:]
    r["p3b_prepare_ms"] = [round(q.get("prepare_ms", 0)) for q in rows3]
    c6 = loadj(runs / "c6.jsonl")[-1]
    r["c6_median_decode_tok_s"] = round(c6.get("median_decode_tok_s", 0), 1)
    A1 = ["330a1176", "61e41661", "206acbcb", "c9d782ad", "5030dfb0", "185f7089"]
    waves = [w for w in loadj(runs / "c6.jsonl") if "wave" in w]
    r["c6_rows_eq_A1"] = all([row["sha256"][:8] for row in w["rows"]] == A1 for w in waves)
    events = [json.loads(l.split(" ", 1)[1]) for l in open(runs / "restores.log") if '"event":"kv_restore"' in l]
    lo, hi = window(runs, "400k2")
    r["kv_restore_events"] = len(events)
    return r


if __name__ == "__main__":
    for a in sys.argv[1:]:
        print(json.dumps(arm(a)))
