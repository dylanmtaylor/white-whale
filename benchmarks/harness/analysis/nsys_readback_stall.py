"""Router read-back stall behind the prompt MoE x staging (docs/notes/prefill-copy-hiding-2026-12-08.md §2.1).

Usage: python3 -I nsys_readback_stall.py CAPTURE.sqlite [X_MB]

For every x staging push (owner -> peer, X_MB, default 125.8 MB) finds the router read-back D2H (~0.59 MB, device 0)
that starts during or right after it and the `route_topk` kernel before that D2H, and prints the read-back start
relative to the top-k end and to the push end (median / mean / range), plus the per-chunk total at 20 layers.
"""
import bisect
import sqlite3
import statistics
import sys


def main(path, x_mb=125.8):
    db = sqlite3.connect(path)
    names = dict(db.execute("select id, value from StringIds"))
    topk = sorted((s, e) for s, e, dev, n in db.execute(
        "select start, end, deviceId, shortName from CUPTI_ACTIVITY_KIND_KERNEL")
        if dev == 0 and 'route_topk' in names.get(n, ''))
    copies = sorted(db.execute("select start, end, bytes, copyKind, deviceId from CUPTI_ACTIVITY_KIND_MEMCPY"))
    pushes = [c for c in copies if abs(c[2] / 1e6 - x_mb) < 0.06]
    reads = [c for c in copies if c[3] == 2 and c[4] == 0 and abs(c[2] - 589824) < 70000]
    stall, after_push = [], []
    for push in pushes:
        i = bisect.bisect_left(reads, (push[0],))
        if i >= len(reads) or reads[i][0] > push[1] + 2e5:
            continue
        read = reads[i]
        j = bisect.bisect_left(topk, (read[0],)) - 1
        if j < 0:
            continue
        stall.append((read[0] - topk[j][1]) / 1e6)
        after_push.append((read[0] - push[1]) / 1e6)
    if not stall:
        print(f"{path}: no matched read-backs ({len(pushes)} pushes)")
        return
    print(f"{path}: {len(pushes)} pushes, {len(stall)} matched read-backs")
    print(f"  read-back start - top-k end ms: median {statistics.median(stall):.2f} mean {statistics.mean(stall):.2f}"
          f" range {min(stall):.2f}-{max(stall):.2f}")
    print(f"  read-back start - push end ms: median {statistics.median(after_push):.3f}")
    print(f"  ~{20 * statistics.mean(stall):.1f} ms per chunk at 20 layers")


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 125.8)
