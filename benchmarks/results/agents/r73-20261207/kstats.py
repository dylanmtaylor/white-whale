"""r72: per-step kernel counts and durations of the hop / producer kernels in a light nsys capture (SQLite export).
Usage: python3 -I kstats.py <sqlite>... ; steps = gather_embed launches on device 0 within the capture.
Per device: launches per step, p50 / mean µs and ms per step for hop_push_kernel, hop_signal_kernel, hop_poll_kernel,
expand_prepare, route_topk_kernel, normalize_rows, prepare. Output one JSON line per file."""
import json, sqlite3, sys
from statistics import median
K = ["hop_push_kernel", "hop_signal_kernel", "hop_poll_kernel", "expand_prepare", "route_topk_kernel", "normalize_rows", "prepare", "gather_embed"]
for f in sys.argv[1:]:
    c = sqlite3.connect(f"file:{f}?mode=ro", uri=True)
    rows = c.execute("select s.value, k.deviceId, k.end - k.start from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id = k.shortName where s.value in (%s)" % ",".join("?" * len(K)), K).fetchall()
    by = {}
    for n, d, t in rows:
        by.setdefault((n, d), []).append(t)
    devs = sorted({d for _, d, _ in rows})
    steps = max(len(by.get(("gather_embed", d), [])) for d in devs) or 1
    out = {"file": f.rsplit("/", 1)[-1], "steps": steps}
    for n in K[:-1]:
        for d in devs:
            v = by.get((n, d), [])
            if v:
                out[f"{n}@{d}"] = {"per_step": round(len(v) / steps, 1), "p50_us": round(median(v) / 1e3, 2), "mean_us": round(sum(v) / len(v) / 1e3, 2), "ms_per_step": round(sum(v) / steps / 1e6, 3)}
    print(json.dumps(out))
