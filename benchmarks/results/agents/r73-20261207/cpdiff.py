"""r72: side-by-side critical-path ledger (nsys_idle_ledger.py --json) of two captures. Usage: python3 -I cpdiff.py <a.json> <b.json>
Prints total, groups and by_cause rows (ms per step, b - a), hop counts per step, and the MoE-entry section."""
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
ca, cb = a["critical_path"], b["critical_path"]
print(f"step  {ca['total']:.2f} -> {cb['total']:.2f}  ({cb['total'] - ca['total']:+.2f})")
def flat(x, pre=""):
    out = {}
    if isinstance(x, dict):
        for k, v in x.items():
            out.update(flat(v, f"{pre}{k} | ") if isinstance(v, (dict, list)) else {f"{pre}{k}": v})
    elif isinstance(x, list):
        for i, v in enumerate(x):
            if isinstance(v, (list, tuple)) and len(v) >= 2 and isinstance(v[0], str):
                out[f"{pre}{v[0]}"] = v[1]
            else:
                out.update(flat(v, f"{pre}{i} | "))
    return out
for key in ("groups", "by_cause", "hop_counts_per_step"):
    fa, fb = flat(ca.get(key, {})), flat(cb.get(key, {}))
    print(f"== {key}")
    for k in sorted(set(fa) | set(fb), key=lambda k: -max(abs(fa.get(k, 0) or 0), abs(fb.get(k, 0) or 0)) if isinstance(fa.get(k, 0) or fb.get(k, 0), (int, float)) else 0):
        va, vb = fa.get(k, 0), fb.get(k, 0)
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)) and max(abs(va), abs(vb)) >= 0.02:
            print(f"   {k:70} {va:8.2f} {vb:8.2f} {vb - va:+7.2f}")
