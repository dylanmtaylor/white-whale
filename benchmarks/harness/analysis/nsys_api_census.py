#!/usr/bin/env python3
"""usage:
  nsys_api_census.py api <sqlite>                 CUDA API calls per step on the engine thread (count, ms, mean us)
  nsys_api_census.py kernels <sqlite A> <sqlite B> whole-step kernel time per (name, device), A against B
  nsys_api_census.py shapes <sqlite> <name,...>    per-launch duration by (name, device, grid)
  nsys_api_census.py polls <sqlite>                hop_poll_kernel spans by (device, previous kernel, next kernel)
Steps are device-0 gather_embed to gather_embed (as nsys_idle_ledger.py). Read-only.
Used for docs/notes/r4-6b-host-light-headsplit-2026-12-07.md section 1."""
import collections, sqlite3, sys


def open_db(path):
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    names = dict(db.execute("select id, value from StringIds"))
    ge = [s for (s,) in db.execute(
        "select k.start from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.shortName = s.id "
        "where s.value = 'gather_embed' and k.deviceId = (select min(deviceId) from CUPTI_ACTIVITY_KIND_KERNEL) "
        "order by k.start")]
    return db, names, ge[0], ge[-1], len(ge) - 1


def api(path):
    db, names, w0, w1, n = open_db(path)
    rows = db.execute("select start, end, nameId, globalTid from CUPTI_ACTIVITY_KIND_RUNTIME "
                      "where start >= ? and start < ?", (w0, w1)).fetchall()
    main = collections.Counter(r[3] for r in rows).most_common(1)[0][0]
    count, dur = collections.Counter(), collections.Counter()
    for s, e, nm, tid in rows:
        if tid != main:
            continue
        k = names[nm].split("_v")[0]
        count[k] += 1
        dur[k] += e - s
    print(f"{path}: {n} steps, {(w1 - w0) / 1e6 / n:.2f} ms per step")
    for k, v in dur.most_common():
        print(f"   {k:28} {count[k] / n:8.1f}/step {v / 1e6 / n:7.3f} ms/step {v / count[k] / 1e3:7.2f} us")
    blocking = (dur["cudaEventSynchronize"] + dur["cudaMemcpy"] + dur["cudaStreamSynchronize"]) / 1e6 / n
    print(f"   host busy (window - blocking syncs) {(w1 - w0) / 1e6 / n - blocking:.2f} ms/step")


def kernel_totals(path):
    db, names, w0, w1, n = open_db(path)
    t = collections.Counter()
    c = collections.Counter()
    for nm, dev, s, e in db.execute("select shortName, deviceId, start, end from CUPTI_ACTIVITY_KIND_KERNEL "
                                    "where start >= ? and start < ?", (w0, w1)):
        t[(names[nm][:30], dev)] += e - s
        c[(names[nm][:30], dev)] += 1
    return {k: (t[k] / 1e3 / n, c[k] / n) for k in t}


def kernels(a_path, b_path):
    a, b = kernel_totals(a_path), kernel_totals(b_path)
    keys = sorted(set(a) | set(b), key=lambda k: -abs(b.get(k, (0, 0))[0] - a.get(k, (0, 0))[0]))
    print(f"{'kernel':32}dev {'A us/step':>10} {'n':>6} {'B us/step':>10} {'n':>6} {'delta':>8}")
    for k in keys[:40]:
        x, y = a.get(k, (0, 0)), b.get(k, (0, 0))
        print(f"{k[0]:32}{k[1]:3} {x[0]:10.1f} {x[1]:6.1f} {y[0]:10.1f} {y[1]:6.1f} {y[0] - x[0]:8.1f}")
    for dev in sorted({k[1] for k in a}):
        print(f"busy dev {dev}: {sum(v[0] for k, v in a.items() if k[1] == dev) / 1e3:.2f} -> "
              f"{sum(v[0] for k, v in b.items() if k[1] == dev) / 1e3:.2f} ms/step")


def shapes(path, wanted):
    db, names, w0, w1, n = open_db(path)
    d = collections.defaultdict(list)
    for nm, dev, gx, gy, gz, s, e in db.execute(
            "select shortName, deviceId, gridX, gridY, gridZ, start, end from CUPTI_ACTIVITY_KIND_KERNEL "
            "where start >= ? and start < ?", (w0, w1)):
        if names[nm] in wanted:
            d[(names[nm], dev, gx, gy, gz)].append((e - s) / 1e3)
    for k, v in sorted(d.items(), key=lambda kv: -sum(kv[1]))[:30]:
        v.sort()
        print(k, f"n/step {len(v) / n:6.1f} mean {sum(v) / len(v):6.2f} p50 {v[len(v) // 2]:6.2f} us/step {sum(v) / n:7.1f}")


def polls(path):
    db, names, w0, w1, n = open_db(path)
    ks = db.execute("select k.start, k.end, k.deviceId, s.value from CUPTI_ACTIVITY_KIND_KERNEL k "
                    "join StringIds s on k.shortName = s.id where k.start >= ? and k.start < ? "
                    "order by k.deviceId, k.start", (w0, w1)).fetchall()
    by = collections.defaultdict(list)
    for i, (s, e, d, nm) in enumerate(ks):
        if not nm.startswith("hop_poll"):
            continue
        prev = ks[i - 1][3] if i and ks[i - 1][2] == d else "?"
        nxt = ks[i + 1][3] if i + 1 < len(ks) and ks[i + 1][2] == d else "?"
        by[(d, prev, nxt)].append((e - s) / 1e3)
    for k, v in sorted(by.items(), key=lambda kv: -sum(kv[1])):
        v.sort()
        print(k, f"n/step {len(v) / n:5.1f} mean {sum(v) / len(v):6.2f} p50 {v[len(v) // 2]:6.2f} ms/step {sum(v) / n / 1e3:5.2f}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "api" and len(sys.argv) == 3:
        api(sys.argv[2])
    elif mode == "kernels" and len(sys.argv) == 4:
        kernels(sys.argv[2], sys.argv[3])
    elif mode == "shapes" and len(sys.argv) == 4:
        shapes(sys.argv[2], set(sys.argv[3].split(",")))
    elif mode == "polls" and len(sys.argv) == 3:
        polls(sys.argv[2])
    else:
        sys.exit(__doc__)
