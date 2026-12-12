#!/usr/bin/env python3
"""gates.py [W E]: session R round-4 gate table (plan turn-ttft-round2 §7). Per run: matched criterion (E against W,
turn_ttft.matched_compare: matched user / tool medians, median paired delta, per-session matched ΔS against ±8 % of W's
sum), the all-request ΔS (closed_compare), user medians on all requests, the E /metrics own_output diff of the step
(prompt_proofs, replays_started/capped, waits, resends, skipped_by_reason), and per-client numbers for udm1."""
import json, sys
from pathlib import Path
from statistics import median
sys.path.insert(0, "/home/theo/llm/white-whale/benchmarks/harness"); sys.path.insert(0, "/home/theo/llm/white-whale/tools")
import turn_ttft as tt  # noqa: E402
O = Path(__file__).resolve().parent
A, B = (sys.argv[1:3] if len(sys.argv) > 2 else ("W", "E"))
RUNS = ["ud1", "ud2", "udp1", "udp2", "udp1h0", "udp2h0", "udx1", "udx2", "udt1a", "udt1b", "udt2a", "udt2b",
        "udpt1a", "udpt2b", "udm1", "udm1s", "udc6"]
KEYS = ["prompt_proofs", "replays_started", "replays_capped", "waits", "wait_max_ms", "resends_matched",
        "resends_mismatched", "restores_exact"]


def oo(boot, run):
    try:
        a = json.loads((O / boot / f"{run}.metrics-before.json").read_text()).get("own_output") or {}
        b = json.loads((O / boot / f"{run}.metrics-after.json").read_text()).get("own_output") or {}
    except (OSError, ValueError):
        return None
    if not b:
        return None
    d = {k: round(b.get(k, 0) - a.get(k, 0), 1) for k in KEYS}
    d["wait_max_ms"] = b.get("wait_max_ms")
    d["skip"] = {k: v - (a.get("skipped_by_reason") or {}).get(k, 0) for k, v in (b.get("skipped_by_reason") or {}).items() if v - (a.get("skipped_by_reason") or {}).get(k, 0)}
    return d


def med(rows, cls):
    t = [r["ttft_s"] for r in rows if r.get("structural") == cls and r.get("ttft_s") is not None]
    return (round(median(t), 3), len(t)) if t else (None, 0)


out = {}
for run in RUNS:
    pa, pb = O / A / f"{run}.jsonl", O / B / f"{run}.jsonl"
    if not (pa.exists() and pb.exists()):
        continue
    ca, cb = tt.chain_rows(pa), tt.chain_rows(pb)
    res = dict(run=run)
    try:
        cc = tt.closed_compare(ca, cb)
        res["all_dS"] = {k: v for k, v in cc.items() if k in ("sessions", "max_session_delta", "mean_session_delta", "waits_b", "incomplete")}
    except Exception as e:  # noqa: BLE001
        res["all_dS"] = f"err {e}"
    try:
        res["matched"] = tt.matched_compare(ca, cb)
    except Exception as e:  # noqa: BLE001
        res["matched"] = f"err {e}"
    ra, rb = tt.classify_run(pa), tt.classify_run(pb)
    res["user_all"] = dict(a=med(ra, "user"), b=med(rb, "user"))
    if run in ("udm1", "udm1s"):
        for c in (0, 1):
            res[f"client{c}"] = dict(user=(med([r for r in ra if r["client"] == c], "user"), med([r for r in rb if r["client"] == c], "user")),
                                     all=(round(sum(r["ttft_s"] or 0 for r in ra if r["client"] == c), 3), round(sum(r["ttft_s"] or 0 for r in rb if r["client"] == c), 3)),
                                     waits_b=[round(r["own_wait_ms"]) for r in rb if r["client"] == c and r.get("own_wait_ms")])
    res["oo_" + B] = oo(B, run)
    res["oo_" + A] = oo(A, run)
    out[run] = res
    m = res["matched"] if isinstance(res["matched"], dict) else {}
    u = (m.get("per_class") or {}).get("user") or {}
    print(f"{run:7} matched n={m.get('n')} unmatched={m.get('unmatched')} user n={u.get('n')} {A}={u.get('median_a')} {B}={u.get('median_b')} d={u.get('median_delta')} "
          f"gate={m.get('gate')} over={m.get('sessions_over_noise')} | user_all {res['user_all']} | oo {res['oo_' + B]}")
(O / f"gates-{A}-{B}.json").write_text(json.dumps(out, indent=1, default=str))
