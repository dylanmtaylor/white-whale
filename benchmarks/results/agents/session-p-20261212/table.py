"""table.py ARM... : per run, per arm: user / tool TTFT median and mean (structural classes), Σ TTFT per session and ΔS
vs W (all requests of a session; request counts differ when texts differ), own-output counters of the step."""
import json, sys
from pathlib import Path
from statistics import mean, median
sys.path.insert(0, "/home/theo/llm/white-whale/benchmarks/harness"); sys.path.insert(0, "/home/theo/llm/white-whale/tools")
import turn_ttft as tt  # noqa: E402
O = Path(".")
arms = sys.argv[1:] or ["W", "E", "EF"]
RUNS = ["ud1", "ud2", "udt1a", "udt1b", "udt2a", "udt2b", "udna", "udnb", "udx1", "udx2", "udm1", "udm1s", "udc6"]


def rows(arm, run, client=None):
    p = O / arm / f"{run}.jsonl"
    if not p.exists():
        return None
    rs = tt.classify_run(p)
    return [r for r in rs if client is None or r["client"] == client]


def st(rs, c):
    t = [r["ttft_s"] for r in rs if r["structural"] == c and r["ttft_s"] is not None]
    return f"{median(t):.3f} / {mean(t):.3f} ({len(t)})" if t else "–"


def sums(rs):
    out = {}
    for r in rs:
        out[r["task"]] = out.get(r["task"], 0) + (r["ttft_s"] or 0)
    return out


def oo(arm, run):
    try:
        b = json.loads((O / arm / f"{run}.metrics-before.json").read_text())["own_output"]
        a = json.loads((O / arm / f"{run}.metrics-after.json").read_text())["own_output"]
    except Exception:
        return ""
    d = lambda k: a[k] - b[k]  # noqa: E731
    sk = {k: a["skipped_by_reason"][k] - b["skipped_by_reason"][k] for k in a["skipped_by_reason"]}
    return (f"started {d('replays_started')}, completed {d('replays_completed')}, handoffs {d('handoffs')}, preempted "
            f"{d('preempted')}, waits {d('waits')} ({d('wait_ms'):.0f} ms), exact restores {d('restores_exact')}, "
            f"matched/mismatched {d('resends_matched')}/{d('resends_mismatched')}, skipped "
            + ", ".join(f"{k} {v}" for k, v in sk.items() if v))


for run in RUNS:
    clients = [None] if run not in ("udm1",) else [0, 1]
    for c in clients:
        w = rows("W", run, c)
        print(f"\n### {run}" + (f" client {c}" if c is not None else ""))
        print("| Arm | user median / mean (n) | tool median / mean (n) | Σ per session | ΔS vs W | requests |")
        print("|---|---|---|---|---|---|")
        for arm in arms:
            rs = rows(arm, run, c)
            if rs is None:
                continue
            s = sums(rs)
            ws = sums(w) if w else {}
            ds = ", ".join(f"{s[t] - ws[t]:+.2f}" for t in s if t in ws) if arm != "W" and w else "–"
            print(f"| {arm} | {st(rs, 'user')} | {st(rs, 'tool')} | {', '.join(f'{v:.2f}' for v in s.values())} | {ds} | {len(rs)} |")
        for arm in arms:
            if arm != "W" and (O / arm / f"{run}.jsonl").exists() and c in (None, 0):
                print(f"- {arm} own_output: {oo(arm, run)}")
