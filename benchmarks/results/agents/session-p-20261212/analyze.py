"""analyze.py OUT RUNSPEC... : session P closed-loop tables. RUNSPEC = <boot>/<run>[:<refboot>/<refrun>].
Per run: TTFT per structural class (first / tool / user) per client, Σ per session and ΔS vs the reference run
(turn_ttft.closed_compare), /metrics own_output diff (after - before), prefix_tier RAM / disk bytes, waits (rows'
own_output_wait_ms, else the requests poller within the run's window)."""
import json, sys
from pathlib import Path
from statistics import mean, median
sys.path.insert(0, "/home/theo/llm/white-whale/benchmarks/harness"); sys.path.insert(0, "/home/theo/llm/white-whale/tools")
import turn_ttft as tt  # noqa: E402

O = Path(sys.argv[1])


def diff(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return {k: diff(a.get(k), b[k]) for k in b if isinstance(b[k], (dict, int, float)) and not isinstance(b[k], bool)}
    if isinstance(b, (int, float)):
        return round(b - (a or 0), 3)
    return None


def load(spec):
    boot, run = spec.split("/")
    rows = tt.classify_run(O / boot / f"{run}.jsonl")
    mb = json.loads((O / boot / f"{run}.metrics-before.json").read_text() or "{}")
    ma = json.loads((O / boot / f"{run}.metrics-after.json").read_text() or "{}")
    return rows, mb, ma


def cls_stats(rows):
    out = {}
    for c in ("first", "tool", "user"):
        t = [r["ttft_s"] for r in rows if r["structural"] == c and r["ttft_s"] is not None]
        if t:
            out[c] = f"n={len(t)} mean={mean(t):.3f} med={median(t):.3f}"
    return out


def poller_waits(boot, rows):
    p = O / f"requests-{boot}.jsonl"
    if not p.exists() or not rows:
        return None
    t0 = min(r["began"] for r in rows if r.get("began")) * 1000 - 2000
    t1 = max(r["end"] for r in rows if r.get("end")) * 1000 + 2000
    xs = [json.loads(l) for l in p.read_text().splitlines()]
    xs = [x for x in xs if t0 <= x.get("started_at", 0) <= t1]
    w = [x["own_output_wait_ms"] for x in xs if x.get("own_output_wait_ms") is not None]
    return dict(requests=len(xs), waits=len(w), sum_ms=round(sum(w), 1), max_ms=max(w) if w else None)


for spec in sys.argv[2:]:
    run, _, ref = spec.partition(":")
    rows, mb, ma = load(run)
    print(f"== {run}" + (f" vs {ref}" if ref else ""))
    for c in sorted({r["client"] for r in rows}):
        rc = [r for r in rows if r["client"] == c]
        print(f"  client {c}: requests {len(rc)}, errors {sum(1 for r in rc if r['ttft_s'] is None)};", cls_stats(rc))
        w = [r["own_wait_ms"] for r in rc if r.get("own_wait_ms") is not None]
        print(f"    row waits: n={len(w)} sum={sum(w):.1f} max={max(w) if w else None}")
    print("  poller waits:", poller_waits(run.split("/")[0], rows))
    oo = diff(mb.get("own_output"), ma.get("own_output")) if ma.get("own_output") else None
    print("  own_output diff:", json.dumps(oo))
    pt = ma.get("prefix_tier") or {}
    print("  prefix_tier after: ram_bytes", pt.get("ram_bytes"), "disk_bytes", pt.get("disk_bytes"),
          "disk diff", diff((mb.get("prefix_tier") or {}).get("disk_bytes"), pt.get("disk_bytes")) if pt else None)
    if ref:
        rrows, _, _ = load(ref)
        for c in sorted({r["client"] for r in rows}):
            cmp = tt.closed_compare([r for r in rrows if r["client"] == c], [r for r in rows if r["client"] == c])
            print(f"  client {c} vs ref: per-session", {k: (v["ttft_sum_a"], v["ttft_sum_b"], v["delta_s"]) for k, v in cmp["sessions"].items()},
                  "incomplete", cmp["incomplete"], "mean dS", cmp["mean_session_delta"])
            print("    ref classes:", cls_stats([r for r in rrows if r["client"] == c]))
