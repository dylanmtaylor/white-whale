"""r82: per-position-bucket host split of the six-client prime's prompt chunks (DS4_PREFILL_TIMING=1 lines; prime window
as prime_chunks.py: first pos=0 chunk of >= 4096 rows up to the seventh). Usage: prime_buckets.py <dir> <label>...
Per arm: chunk count, sum total_s, gap sum, then per 64k bucket of chunk start position (full 12288-row chunks... any
chunk >= 4096 rows): n, mean total / attention (holds the index layers' select) / moe / engram_apply / router_wait /
expand / shared_expert ms. --keys a,b,c replaces the phase list."""
import gzip, re, sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
d = Path(sys.argv[1]); args = sys.argv[2:]
KEYS = ["total_ms", "attention_ms", "moe_ms", "engram_apply_ms", "router_wait_ms", "expand_ms", "shared_expert_ms", "move20_ms"]
if "--keys" in args:
    i = args.index("--keys"); KEYS = [k if k.endswith("_ms") else k + "_ms" for k in args[i + 1].split(",")]; del args[i:i + 2]
for L in args:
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
        v = {k: float(x) for k, x in re.findall(r"(\w+)=([\d.]+)", l)}
        v["rows"] = r; v["pos"] = pos
        rows.append(v)
    print(f"{L}: chunks {len(rows)} sum_total_s {sum(v.get('total_ms', 0) for v in rows) / 1e3:.2f} gap_s {sum(v.get('gap_ms', 0) for v in rows) / 1e3:.2f}")
    b = defaultdict(list)
    for v in rows:
        if v["rows"] >= 4096: b[v["pos"] // 65536].append(v)
    print("   bucket   n  " + " ".join(f"{k[:-3]:>13}" for k in KEYS))
    for k in sorted(b):
        vs = b[k]
        print(f"  {k * 64:3}-{k * 64 + 64:3}k {len(vs):3}  " + " ".join(f"{mean(v.get(x, 0) for v in vs):13.1f}" for x in KEYS))
