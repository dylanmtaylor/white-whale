"""r81: all 100k needle rows of the given arms (seed 3901 + extra seeds), side by side: content/reasoning hash prefix per
(seed, depth), free VRAM before the request, HTTP errors. usage: nhash_cmp.py <dir> <label>..."""
import json, sys
from pathlib import Path
d = Path(sys.argv[1]); labels = sys.argv[2:]; tab = {}
for L in labels:
    for f in sorted(d.glob(f"{L}-nhash*.jsonl")):
        for l in f.read_text().splitlines():
            if not l.startswith("{"): continue
            r = json.loads(l); k = (r.get("seed", 3901), r["depth"])
            v = f"HTTP{r['http_error']}" if "http_error" in r else f"{r['content_sha'][:6]}/{r['reasoning_sha'][:6]}"
            fm = r.get("free_mib_before") or {}
            tab.setdefault(k, {})[L] = f"{v} ({fm.get('1', '?')}/{fm.get('2', '?')})"
print("seed/depth".ljust(12) + "".join(L.ljust(30) for L in labels) + "same")
for k in sorted(tab):
    vals = [tab[k].get(L, "-") for L in labels]
    print(f"{k[0]}/{k[1]}".ljust(12) + "".join(v.ljust(30) for v in vals) + ("  yes" if len({v.split(' ')[0] for v in vals}) == 1 else "  NO"))
