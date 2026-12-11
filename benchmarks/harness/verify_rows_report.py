#!/usr/bin/env python3
"""verify_rows_report.py DIR [DIR...]: tables for verify_rows.sh sessions (plans/verify-row-cost-bracket.md).

Per arm and run: steps, rows / step (1 + proposed / step, learned + lookup), accepted and proposed per step, tokens
per step, step ms (decode seconds / steps, C1), decode tok/s (C1) or aggregate and per-client tok/s (C3), thinking
tokens per task, session sha; for the greedy pass also the poller's mean forward_ms_p50 and ring mean (samples whose
256-step window is full and decoding). Then the least-squares fit of step ms and forward ms on rows / step over the
greedy passes: the slope is the marginal cost of one verified row."""
import json, pathlib, sys

TAGS = ["greedy", "p1-s1000", "p1-s20261210", "d1-s20261210", "p3-s1000"]


def load(p):
    try:
        return json.loads(pathlib.Path(p).read_text())
    except Exception:
        return None


def summary(p):
    try:
        lines = [json.loads(x) for x in pathlib.Path(p).read_text().splitlines() if x.strip()]
    except Exception:
        return None
    s = [x for x in lines if x.get("summary")]
    tasks = [x for x in lines if not x.get("summary") and "task" in x and "sha256" in x]
    return (s[-1] if s else None), tasks


def poll_stats(p):
    rows = []
    try:
        rows = [json.loads(x) for x in pathlib.Path(p).read_text().splitlines() if x.strip()]
    except Exception:
        return None
    fw, mean, p50 = [], [], []
    for a, b in zip(rows, rows[1:]):
        s = b.get("step") or {}
        if s.get("steps_in_window") != 256 or not b.get("steps") or not a.get("steps"):
            continue
        # a full window of decode: at least 256 steps since the previous sample, tokens advancing
        if b["steps"] - a["steps"] < 200 or b["generated"] <= a["generated"]:
            continue
        if s.get("forward_ms_p50") is not None:
            fw.append(s["forward_ms_p50"])
        mean.append(s["mean"]); p50.append(s["p50"])
    if not mean:
        return None
    avg = lambda v: sum(v) / len(v) if v else None
    return dict(samples=len(mean), forward_p50=avg(fw), ring_mean=avg(mean), ring_p50=avg(p50))


def run_row(d, tag):
    m0, m1 = load(d / f"metrics-{tag}-before.json"), load(d / f"metrics-{tag}-after.json")
    sm = summary(d / f"{tag}.jsonl")
    if not (m0 and m1 and sm and sm[0]):
        return None
    s, tasks = sm
    dl = lambda k: (m1.get(k) or 0) - (m0.get(k) or 0)
    steps, prop, acc, gen = dl("batch_steps"), dl("draft_proposed"), dl("draft_accepted"), dl("generated_tokens")
    r = dict(arm=d.name, tag=tag, steps=steps, rows=1 + prop / steps, acc=acc / steps, prop=prop / steps,
             tps=gen / steps, out=s.get("output_tokens"), reasoning=s.get("reasoning_tokens"),
             ntasks=len(tasks) or None, sha=(s.get("sha256") or "")[:12], clients=s.get("clients"),
             tok_s=s.get("decode_tok_s"), agg=s.get("aggregate_tok_s"), wall=s.get("wall_s"),
             spec=s.get("spec"), log_acc=s.get("accepted_per_step"), log_prop=s.get("proposed_per_step"))
    if r["tok_s"]:
        r["step_ms"] = 1000 * s["output_tokens"] / r["tok_s"] / steps
    cs = s.get("clients_summary")
    if isinstance(cs, list):
        r["per_client"] = [c.get("decode_tok_s") for c in cs]
    elif isinstance(cs, dict):
        r["per_client"] = [v.get("decode_tok_s") for v in cs.values() if isinstance(v, dict)]
    if tag == "greedy":
        r["poll"] = poll_stats(d / "poll-greedy.jsonl")
    return r


def fit(xs, ys):
    n = len(xs); mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    a = my - b * mx
    res = [y - (a + b * x) for x, y in zip(xs, ys)]
    return a, b, max(abs(e) for e in res)


def main():
    rows = []
    for arg in sys.argv[1:]:
        for d in sorted(pathlib.Path(arg).iterdir()):
            if d.is_dir() and (d / "meta").exists():
                for t in TAGS:
                    r = run_row(d, t)
                    if r:
                        rows.append(r)
    f = lambda v, p=".3f": "-" if v is None else format(v, p)
    print("| Arm | Run | sha | tok/s (C1) / aggregate | per client | step ms | rows/step | acc/step | prop/step | tokens/step | thinking tok/task | fwd p50 ms | ring mean ms |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        po = r.get("poll") or {}
        tt = r["reasoning"] / r["ntasks"] if r.get("ntasks") and r.get("reasoning") else None
        print(f"| {r['arm']} | {r['tag']} | `{r['sha']}` | {f(r['tok_s'] or r['agg'], '.1f')} | "
              f"{' / '.join(f(x, '.1f') for x in r.get('per_client') or []) or '-'} | {f(r.get('step_ms'), '.2f')} | "
              f"{f(r['rows'])} | {f(r['acc'])} | {f(r['prop'])} | {f(r['tps'])} | {f(tt, '.0f')} | "
              f"{f(po.get('forward_p50'), '.2f')} | {f(po.get('ring_mean'), '.2f')} |")
    g = [r for r in rows if r["tag"] == "greedy" and r.get("step_ms")]
    if len(g) >= 2:
        a, b, e = fit([r["rows"] for r in g], [r["step_ms"] for r in g])
        print(f"\nstep ms = {a:.3f} + {b:.4f} x rows/step  (n={len(g)}, max residual {e:.3f} ms)")
        gp = [r for r in g if (r.get("poll") or {}).get("forward_p50")]
        if len(gp) >= 2:
            a2, b2, e2 = fit([r["rows"] for r in gp], [r["poll"]["forward_p50"] for r in gp])
            a3, b3, e3 = fit([r["rows"] for r in gp], [r["poll"]["ring_mean"] - r["poll"]["forward_p50"] for r in gp])
            print(f"forward p50 ms = {a2:.3f} + {b2:.4f} x rows/step (max residual {e2:.3f})")
            print(f"ring mean - forward p50 (draft + confidence + finish + host) = {a3:.3f} + {b3:.4f} x rows/step (max residual {e3:.3f})")
        for r in g:
            print(f"  {r['arm']}: rows {r['rows']:.3f} step {r['step_ms']:.3f} tokens/step {r['tps']:.3f} "
                  f"ms/token {r['step_ms'] / r['tps']:.3f}")


if __name__ == "__main__":
    main()
