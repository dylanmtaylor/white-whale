"""r73 split-argmax gate: per step, the target head's tail on the owner (device 1). Window = from the last mx_project on
either device that starts before the owner's first sampling kernel of the step (score_parts on device 1 in the control,
finish_split on device 1 with DS4_SPLIT_ARGMAX) to the end of that sampling kernel. Counts PtoP copies >= 2 MB / >= 10 MB
and interleave kernels starting inside the window, the window length, and both-idle time (no kernel on either GPU) in it.
Usage: python3 -I tailcheck.py <sqlite>..."""
import json, sqlite3, sys, bisect
for f in sys.argv[1:]:
    c = sqlite3.connect(f"file:{f}?mode=ro", uri=True)
    S = dict(c.execute("select id, value from StringIds"))
    ks = [(S.get(n, ""), d, s, e) for n, d, s, e in c.execute("select shortName, deviceId, start, end from CUPTI_ACTIVITY_KIND_KERNEL")]
    devs = sorted({d for _, d, _, _ in ks}); d0, d1 = devs[0], devs[-1]
    ge = sorted(s for n, d, s, e in ks if n == "gather_embed" and d == d0)
    mx = sorted(s for n, d, s, e in ks if n == "mx_project")
    sel = sorted((s, e, n) for n, d, s, e in ks if d == d1 and n in ("score_parts", "finish_split"))
    cp = c.execute("select start, bytes from CUPTI_ACTIVITY_KIND_MEMCPY where copyKind = 10").fetchall()
    il = sorted(s for n, d, s, e in ks if "interleave" in n)
    iv = sorted((s, e) for n, d, s, e in ks)
    n = 0; tot = {"win_us": 0, "p2p_ge2": 0, "p2p_ge10": 0, "p2p_MB": 0, "interleave": 0, "both_idle_us": 0}
    for a, b in zip(ge, ge[1:]):
        first = [x for x in sel if a <= x[0] < b]
        if not first: continue
        # control: first score_parts on owner; split: first finish_split
        want = "finish_split" if any(x[2] == "finish_split" for x in first) else "score_parts"
        s0, e0, _ = next(x for x in first if x[2] == want)
        i = bisect.bisect_left(mx, s0) - 1
        if i < 0 or mx[i] < a: continue
        w0, w1 = mx[i], e0; n += 1
        tot["win_us"] += (w1 - w0) / 1e3
        for s, by in cp:
            if w0 <= s < w1:
                tot["p2p_ge2"] += by >= 2e6; tot["p2p_ge10"] += by >= 10e6; tot["p2p_MB"] += by / 1e6
        tot["interleave"] += sum(1 for s in il if w0 <= s < w1)
        # both idle inside the window
        busy = sorted((max(s, w0), min(e, w1)) for s, e in iv if s < w1 and e > w0)
        cur = w0; idle = 0
        for s, e in busy:
            if s > cur: idle += s - cur
            cur = max(cur, e)
        idle += max(0, w1 - cur); tot["both_idle_us"] += idle / 1e3
    print(json.dumps({"file": f.rsplit("/", 1)[-1], "steps": n} | {k: round(v / max(n, 1), 3) for k, v in tot.items()}))
