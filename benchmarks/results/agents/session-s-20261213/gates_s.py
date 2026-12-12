#!/usr/bin/env python3
"""gates_s.py [W E]: session S round-5 gate table (plan turn-ttft-round2 §8 with review r5 F3). Per run: matched
criterion (E against W), all-request ΔS, user medians, the /metrics own_output diff (prompt_proofs, replays, waits,
resends matched / mismatched / neutral, yields, skipped), per-client numbers for udm1 / udm1s, and every wait
(own_output_wait_ms > 0, from the 1 s requests[] poller) classified by cause: the latest `own-output replay` log line
before the request's admission (arrival + wait) started AFTER the arrival (fail, F3) or before it (in flight, allowed)."""
import gzip, json, re, sys
from datetime import datetime
from pathlib import Path
from statistics import median
sys.path.insert(0, "/home/theo/llm/white-whale/benchmarks/harness"); sys.path.insert(0, "/home/theo/llm/white-whale/tools")
import turn_ttft as tt  # noqa: E402
O = Path(__file__).resolve().parent
A, B = (sys.argv[1:3] if len(sys.argv) > 2 else ("W", "E"))
RUNS = ["ud1", "udx1", "ud2", "udx2", "udm1", "udm1s"]
KEYS = ["prompt_proofs", "replays_started", "replays_capped", "waits", "resends_matched", "resends_mismatched",
        "resends_neutral", "yields", "restores_exact"]
LINE = re.compile(r"^(\S+Z) own-output replay tokens=(\d+) from=(\d+) rows=(\d+)")


def oo(boot, run):
    try:
        a = json.loads((O / boot / f"{run}.metrics-before.json").read_text()).get("own_output") or {}
        b = json.loads((O / boot / f"{run}.metrics-after.json").read_text()).get("own_output") or {}
    except (OSError, ValueError):
        return None
    if not b:
        return None
    d = {k: round(b.get(k, 0) - a.get(k, 0), 1) for k in KEYS}
    d["skip"] = {k: v - (a.get("skipped_by_reason") or {}).get(k, 0) for k, v in (b.get("skipped_by_reason") or {}).items() if v - (a.get("skipped_by_reason") or {}).get(k, 0)}
    return d


def med(rows, cls):
    t = [r["ttft_s"] for r in rows if r.get("structural") == cls and r.get("ttft_s") is not None]
    return (round(median(t), 3), len(t)) if t else (None, 0)


def ts(s):  # docker -t timestamp (UTC, ns) -> epoch ms
    s = s.rstrip("Z"); base, frac = (s.split(".") + ["0"])[:2]
    return datetime.fromisoformat(base + "+00:00").timestamp() * 1000 + float("0." + frac) * 1000


def replays(boot, run):
    p = O / boot / f"{run}.engine.log.gz"
    if not p.exists():
        return []
    out = []
    for l in gzip.open(p, "rt", errors="replace"):
        m = LINE.match(l)
        if m:
            out.append(dict(t=ts(m[1]), tokens=int(m[2]), frm=int(m[3]), rows=int(m[4])))
    return out


def waits(boot, run):
    """Poller rows of this run's window with own_output_wait_ms > 0, classified against the run's replay lines."""
    jl = O / boot / f"{run}.jsonl"
    sess = [s for s in (json.loads(l) for l in jl.open()) if "t0" in s] if jl.exists() else []
    if not sess:
        return []
    t0, t1 = min(s["t0"] for s in sess) * 1000, max(s["t1"] for s in sess) * 1000
    by_prompt = {}
    for s in sess:
        for r in s.get("rows") or []:
            by_prompt.setdefault(r.get("prompt_tokens"), []).append((s.get("client"), s["task"], r.get("turn"), r.get("request")))
    rp = replays(boot, run)
    res = []
    pf = O / f"requests-{boot}.jsonl"
    for l in (pf.open() if pf.exists() else []):
        q = json.loads(l)
        if not (t0 - 2000 <= q["started_at"] <= t1 + 2000) or not q.get("own_output_wait_ms"):
            continue
        arr, w = q["started_at"], q["own_output_wait_ms"]
        cand = [x for x in rp if x["t"] <= arr + w]
        last = cand[-1] if cand else None
        cause = "unknown" if last is None else ("after_arrival" if last["t"] > arr else "in_flight")
        res.append(dict(id=q["id"], prompt=q["prompt_tokens"], wait_ms=round(w, 1), who=by_prompt.get(q["prompt_tokens"]),
                        replay=last, replay_start_minus_arrival_ms=None if last is None else round(last["t"] - arr, 1),
                        cause=cause))
    return res


out = {}
for run in RUNS:
    pa, pb = O / A / f"{run}.jsonl", O / B / f"{run}.jsonl"
    res = dict(run=run)
    if pa.exists() and pb.exists():
        ca, cb = tt.chain_rows(pa), tt.chain_rows(pb)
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
                                         n=(sum(1 for r in ra if r["client"] == c), sum(1 for r in rb if r["client"] == c)))
    res["oo_" + B], res["oo_" + A] = oo(B, run), oo(A, run)
    res["waits_" + B] = waits(B, run)
    res["replays_" + B] = len(replays(B, run))
    out[run] = res
    m = res.get("matched") if isinstance(res.get("matched"), dict) else {}
    u = (m.get("per_class") or {}).get("user") or {}
    print(f"{run:6} matched n={m.get('n')} unm={m.get('unmatched')} user n={u.get('n')} {A}={u.get('median_a')} {B}={u.get('median_b')} d={u.get('median_delta')} "
          f"gate={m.get('gate')} over={m.get('sessions_over_noise')} | user_all {res.get('user_all')} | all_dS {res.get('all_dS')}\n   oo {res['oo_' + B]}\n   waits {[(w['wait_ms'], w['cause'], w['replay_start_minus_arrival_ms'], w['who']) for w in res['waits_' + B]]}")
    for c in (0, 1):
        if f"client{c}" in res:
            print(f"   client{c} {res[f'client{c}']}")
(O / f"gates-{A}-{B}.json").write_text(json.dumps(out, indent=1, default=str))
