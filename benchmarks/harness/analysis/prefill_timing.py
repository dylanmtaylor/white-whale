#!/usr/bin/env python3
"""Summarise a prime's `WW_PREFILL_TIMING=1` server log (+ optionally the six_streams prime JSONL).

usage: prefill_timing.py <server.log[.gz]> [prime.jsonl] [--min-rows 4096]

Prints: chunk count and rows, wall sum, per-chunk total_ms by position bucket (64k buckets), the host phase split
(mean ms per chunk, over all chunks), the inter-chunk gap sum, the session order (which session's chunk ran next,
inferred from positions: round-robin vs serial), prefill completion times per session (`prefill tokens=` lines),
and with the prime JSONL each stream's TTFT and the delay from its own prefill end / the last prefill end to its
first token. Log lines need `docker logs -t` timestamps.
"""
import gzip, json, re, sys
from collections import defaultdict
from datetime import datetime, timezone


def ts(s):
    m = re.match(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)\.?(\d*)Z", s)
    if not m:
        return None
    sec = datetime.strptime(m.group(1), "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
    return sec + float("0." + (m.group(2) or "0"))


# WW_COLD_RESIDENT_FIRST counts (plain integers, not *_ms; absent on older images = 0).
COLD_KEYS = ("cold_from_cache", "cold_from_host", "cold_host_resident")


def main():
    a = sys.argv[1:]
    log = a[0]
    prime = a[1] if len(a) > 1 and not a[1].startswith("--") else None
    min_rows = int(a[a.index("--min-rows") + 1]) if "--min-rows" in a else 4096
    op = gzip.open if log.endswith(".gz") else open
    chunks, done = [], []
    for line in op(log, "rt", errors="replace"):
        t, _, rest = line.partition(" ")
        tt = ts(t)
        if tt is None:
            continue
        if rest.startswith("prefill-timing pos="):
            kv = dict(re.findall(r"(\w+)=([\w.]+)", rest))
            chunks.append(dict(t=tt, pos=int(kv["pos"]), rows=int(kv["rows"]), skip=kv.get("skip_decoder"),
                               cold=tuple(int(kv.get(k, 0)) for k in COLD_KEYS),
                               **{k[:-3]: float(v) for k, v in kv.items() if k.endswith("_ms")}))
        elif rest.startswith("prefill tokens="):
            kv = dict(re.findall(r"(\w+)=([\w.]+)", rest))
            done.append(dict(t=tt, tokens=int(kv["tokens"]), reused=int(kv["reused"]), seconds=float(kv["seconds"])))
    big = [c for c in chunks if c["rows"] >= min_rows or c["pos"] > 0]
    # the prime: the run of chunks after the boot warm-up (warm-up chunks come before the first 'prefill tokens' of
    # a >100k prompt); keep chunks that belong to prompts finishing with tokens >= 100000
    long_done = [d for d in done if d["tokens"] >= 100000 and d["reused"] == 0]
    if long_done:
        t_first_start = min(d["t"] - d["seconds"] for d in long_done)
        t_last_end = max(d["t"] for d in long_done)
        big = [c for c in chunks if t_first_start - 1 <= c["t"] <= t_last_end + 1]
    n = len(big)
    if not n:
        print("no prefill-timing chunks"); return
    rows = sum(c["rows"] for c in big)
    wall = sum(c["total"] for c in big) / 1e3
    gaps = sum(c["gap"] for c in big) / 1e3
    span = big[-1]["t"] - (big[0]["t"] - big[0]["total"] / 1e3)
    print(f"chunks {n}, rows {rows:,}, chunk wall sum {wall:.1f} s, engine gap sum {gaps:.1f} s, first chunk start -> last chunk end {span:.1f} s")
    print(f"  aggregate {rows / span:,.0f} tok/s over the span; per-chunk mean {wall / n * 1e3:.0f} ms ({rows / wall:,.0f} tok/s inside chunks)")
    sizes = defaultdict(int)
    for c in big:
        sizes[c["rows"]] += 1
    print("  chunk sizes: " + ", ".join(f"{k}x{v}" for k, v in sorted(sizes.items(), key=lambda x: -x[1])))
    # per position bucket
    B = 65536
    buckets = defaultdict(list)
    for c in big:
        buckets[c["pos"] // B].append(c)
    keys = ["total", "attention", "moe", "router_wait", "routes", "engram_apply", "move20", "embed", "expand", "cap_reclaim_sum",
            "cap_free_sum", "gap"]
    print("\n pos bucket | chunks | ms/chunk | ms per 1k rows | " + " | ".join(keys[1:]))
    for b in sorted(buckets):
        cs = buckets[b]
        r = sum(c["rows"] for c in cs)
        print(f" {b * 64:>4}k-{(b + 1) * 64}k | {len(cs):>3} | {sum(c['total'] for c in cs) / len(cs):7.1f} | "
              f"{sum(c['total'] for c in cs) / r * 1e3:6.1f} | " +
              " | ".join(f"{sum(c.get(k, 0) for c in cs) / len(cs):6.1f}" for k in keys[1:]))
    print("\n mean host split per chunk (ms, all fields > 0.05):")
    allk = [k for k in big[0] if k not in ("t", "pos", "rows", "skip", "cold")]
    print("  " + ", ".join(f"{k} {sum(c.get(k, 0) for c in big) / n:.1f}" for k in allk if sum(c.get(k, 0) for c in big) / n > 0.05))
    cache, host, resident = (sum(c["cold"][i] for c in big) for i in range(3))
    if cache + host:
        # WW_COLD_RESIDENT_FIRST: share of cold-plan expert reads served from VRAM (=1), or that could be (probe).
        print(f"  cold-plan experts per chunk: from cache {cache / n:.0f}, from host {host / n:.0f} "
              f"(of which resident {resident / n:.0f}); served from cache {cache / (cache + host):.1%}, "
              f"resident share {(cache + resident) / (cache + host):.1%}")
    skips = defaultdict(list)
    for c in big:
        skips[c["skip"]].append(c["total"])
    print("  skip_decoder: " + ", ".join(f"{k}: {len(v)} chunks, {sum(v) / len(v):.0f} ms mean" for k, v in skips.items()))
    # interleave: sequence of positions; a new session starts when pos == 0
    seq = [c["pos"] for c in big]
    print(f"\n chunk order (first 18 positions): {seq[:18]}")
    rr = sum(1 for i in range(1, len(seq)) if seq[i] <= seq[i - 1])
    print(f"  position non-increasing transitions {rr} of {len(seq) - 1} (round-robin across sessions if ~5/6 of them)")
    print("\n prefill completions (server): " + "; ".join(
        f"{d['tokens']} tok in {d['seconds']:.1f} s at +{d['t'] - big[0]['t'] + big[0]['total'] / 1e3:.1f} s" for d in long_done))
    if prime:
        d = json.loads(open(prime).readline())
        t0 = min(x["t"] - x["seconds"] for x in long_done) if long_done else None
        print(f"\n prime: seconds {d['seconds']:.1f}, aggregate decode {d.get('aggregate_decode_tok_s', 0):.0f} tok/s")
        ends = sorted(x["t"] for x in long_done)
        for r in d["rows"]:
            print(f"  agent {r['agent']}: ttft {r['ttft_s']:.2f} s, first {r['first_s']:.2f} s, last {r['last_s']:.2f} s, decode {r['decode_tok_s']:.0f} tok/s")
        if t0 is not None and ends:
            # the client's t0 is the request send time ~= server admission (prefill seconds count from admission)
            print("  server prefill end offsets from first admission: " + ", ".join(f"{e - t0:.2f}" for e in ends))
            ttfts = sorted(r["ttft_s"] for r in d["rows"])
            print("  sorted client TTFTs: " + ", ".join(f"{x:.2f}" for x in ttfts))
            print(f"  first token after the last prefill end: {ttfts[-1] - (ends[-1] - t0):+.2f} s (max TTFT - last end); "
                  f"earliest finisher waited {ttfts[0] - (ends[0] - t0):+.2f} s for its first token")


if __name__ == "__main__":
    main()
