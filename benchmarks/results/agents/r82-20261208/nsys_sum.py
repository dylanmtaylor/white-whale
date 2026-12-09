"""r82: compact per-capture summary of nsys_prefill.py --json outputs: per full chunk (12288 rows) pos, wall, busy per
GPU, both / neither / copy_only, indexer per GPU, residual_hc d0, attention / moe phase walls; then the means.
Usage: nsys_sum.py <x.prefill.json>..."""
import json, sys
from statistics import mean
for p in sys.argv[1:]:
    j = json.load(open(p)); ch = [c for c in j["chunks"] if c["rows"] == 12288]
    def f(c, d, k): return c["families"].get(d, {}).get(k, 0.0)
    rows = [(c["pos"], c["wall_ms"], c["busy_d0"], c["busy_d1"], c["both"], c["neither"], c["copy_only"], f(c, "d0", "indexer"), f(c, "d1", "indexer"),
             f(c, "d0", "residual_hc"), f(c, "d0", "embed_engram"), c["phases"].get("attention", {}).get("wall_ms", 0), c["phases"].get("moe", {}).get("wall_ms", 0),
             c["phases"].get("moe", {}).get("neither", 0)) for c in ch]
    print(f"{p}: {len(rows)} full chunks, pos {min(r[0] for r in rows)}-{max(r[0] for r in rows)}")
    names = ["wall", "busy0", "busy1", "both", "neither", "copy_only", "idx0", "idx1", "res_hc0", "engram0", "attn_wall", "moe_wall", "moe_neither"]
    print("  mean " + " ".join(f"{n} {mean(r[i + 1] for r in rows):.1f}" for i, n in enumerate(names)))
