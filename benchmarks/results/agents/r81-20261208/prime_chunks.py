"""r80: host phase means of the six-client prime's prompt chunks (DS4_PREFILL_TIMING=1 lines; the prime = from the first
pos=0 chunk of >= 4096 rows to the line before the seventh such pos=0 chunk). Usage: prime_chunks.py <dir> <label>...
Prints per arm: full chunks (12288 rows), sum and mean of total_ms, mean of the main phases, gap sum, and mixed / head-
parallel / upload counters when present."""
import gzip, re, sys
from pathlib import Path
from statistics import mean
d = Path(sys.argv[1])
KEYS = ["total_ms", "gap_ms", "attention_ms", "moe_ms", "router_wait_ms", "routes_ms", "shared_expert_ms", "move20_ms",
        "engram_wait_ms", "expand_ms", "tail_ms", "uploads_x1000_ms", "head_parallel_layers_x1000_ms", "cold_hits_x1000_ms"]
for L in sys.argv[2:]:
    rows = []; starts = 0; serving = False
    for l in gzip.open(d / f"{L}.server.log.gz", "rt", errors="replace"):
        if not serving:
            serving = " serving" in l[:60] and "prefill-timing" not in l
            continue
        if "prefill-timing" not in l: continue
        m = re.search(r"pos=(\d+) rows=(\d+)", l)
        if not m: continue
        pos, r = int(m.group(1)), int(m.group(2))
        if pos == 0 and r >= 4096:
            starts += 1
            if starts == 7: break
        if starts == 0: continue
        v = {k: float(x) for k, x in re.findall(r"(\w+)=([\d.]+)", l) if k in KEYS}
        v["rows"] = r; v["lanes"] = "lanes=2" in l
        rows.append(v)
    full = [v for v in rows if v["rows"] == 12288]
    out = [f"{L:4} chunks {len(rows)} full {len(full)} sum_total_s {sum(v['total_ms'] for v in rows) / 1e3:.1f} gap_s {sum(v.get('gap_ms', 0) for v in rows) / 1e3:.1f}"]
    for k in KEYS[0:1] + KEYS[2:]:
        xs = [v[k] for v in full if k in v]
        if xs: out.append(f"{k.replace('_ms', '').replace('_x1000', '')} {mean(xs):.2f}")
    print(" | ".join(out))
