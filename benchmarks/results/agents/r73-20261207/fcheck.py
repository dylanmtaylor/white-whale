"""r73 feature checks on a light nsys capture (SQLite export). Usage: python3 -I fcheck.py <sqlite>...
steps = gather_embed launches on device 0. Per step: PtoP copies >= 2 MB / >= 10 MB (count, MB), the largest PtoP sizes;
kernels matching interleave / mx_project / score_parts / finish_split; H2D copies < 64 KiB by stream (count);
cudaMemGetInfo calls (all, and inside res_acquire NVTX ranges of the calling thread); cudaStreamWaitEvent calls.
One JSON line per file."""
import json, sqlite3, sys, bisect
from collections import Counter
for f in sys.argv[1:]:
    c = sqlite3.connect(f"file:{f}?mode=ro", uri=True)
    S = dict(c.execute("select id, value from StringIds"))
    ks = c.execute("select k.shortName, k.deviceId, k.start from CUPTI_ACTIVITY_KIND_KERNEL k").fetchall()
    ge = sorted(t for n, d, t in ks if S.get(n) == "gather_embed" and d == min(dd for _, dd, _ in ks))
    steps = max(len(ge) - 1, 1); t0, t1 = (ge[0], ge[-1]) if len(ge) > 1 else (min(t for *_, t in ks), max(t for *_, t in ks))
    out = {"file": f.rsplit("/", 1)[-1], "steps": steps}
    kc = Counter()
    for n, d, t in ks:
        if not (t0 <= t < t1): continue
        name = S.get(n, "")
        for pat in ("interleave", "mx_project", "score_parts", "finish_split", "transform_heads", "normalize_rows"):
            if pat in name: kc[f"{pat}@{d}"] += 1
    out["kernels_per_step"] = {k: round(v / steps, 2) for k, v in sorted(kc.items())}
    cp = c.execute("select copyKind, bytes, streamId, deviceId, start from CUPTI_ACTIVITY_KIND_MEMCPY where start >= ? and start < ?", (t0, t1)).fetchall()
    p2p = [b for k, b, *_ in cp if k == 10]
    out["ptop_per_step"] = {"all": round(len(p2p) / steps, 2), "ge2MB": round(sum(b >= 2e6 for b in p2p) / steps, 2), "ge10MB": round(sum(b >= 10e6 for b in p2p) / steps, 2),
                            "MB_per_step": round(sum(p2p) / steps / 1e6, 2),
                            "ge2MB_non_slot": round(sum(b >= 2e6 and b != 13315584 for b in p2p) / steps, 2), "ge10MB_non_slot": round(sum(b >= 10e6 and b != 13315584 for b in p2p) / steps, 2), "largest": sorted(Counter(p2p).most_common(), key=lambda x: -x[0])[:6]}
    sh = Counter((d, s) for k, b, s, d, _ in cp if k == 1 and b < 65536)
    out["small_h2d_per_step"] = {f"dev{d}/stream{s}": round(v / steps, 2) for (d, s), v in sorted(sh.items())}
    api = c.execute("select r.nameId, r.globalTid, r.start, r.end from CUPTI_ACTIVITY_KIND_RUNTIME r where r.start >= ? and r.start < ?", (t0, t1)).fetchall()
    mg = [(tid, s) for n, tid, s, e in api if S.get(n, "").startswith("cudaMemGetInfo")]
    out["memgetinfo_per_step"] = round(len(mg) / steps, 2)
    out["memgetinfo_us_per_call"] = round(sum(e - s for n, tid, s, e in api if S.get(n, "").startswith("cudaMemGetInfo")) / max(len(mg), 1) / 1e3, 1)
    out["streamwaitevent_per_step"] = round(sum(S.get(n, "").startswith("cudaStreamWaitEvent") for n, *_ in api) / steps, 1)
    nv = c.execute("select coalesce(text, (select value from StringIds where id = textId)), globalTid, start, end from NVTX_EVENTS where end is not null and start < ? and end > ?", (t1, t0)).fetchall()
    ra = {}
    for txt, tid, s, e in nv:
        if txt == "res_acquire": ra.setdefault(tid, []).append((s, e))
    inr = 0
    for tid, s in mg:
        r = sorted(ra.get(tid, [])); i = bisect.bisect_right(r, (s, 1 << 62)) - 1
        if i >= 0 and r[i][0] <= s <= r[i][1]: inr += 1
    out["memgetinfo_in_res_acquire_per_step"] = round(inr / steps, 2)
    out["res_acquire_ms_per_step"] = round(sum(e - s for v in ra.values() for s, e in v if t0 <= s < t1) / steps / 1e6, 3)
    print(json.dumps(out))
