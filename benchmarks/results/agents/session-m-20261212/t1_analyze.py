"""t1_analyze.py FILE... (session M copy of session I analyze.py, + rows/step): per-half rows from app_build JSONL (task records + log record).
Per file and half: learned accepted/round, learned proposed/round, tokens/step, step ms, decode tok/s, tasks' hashes."""
import json, sys, pathlib
HALVES = {"A": ["plan-configurator-state", "plan-rust-async"], "B": ["plan-fastapi-review", "plan-dashboard-spec"]}
def load(p):
    L = [json.loads(x) for x in open(p) if x.strip()]
    tasks = {x["task"]: x for x in L if "task" in x and "sha256" in x and not x.get("summary")}
    lg = [x for x in L if x.get("log")]
    spec = {k: v["spec"] for k, v in (lg[-1]["tasks"] if lg else {}).items()}
    return tasks, spec
def half(tasks, spec, names):
    names = [n for n in names if n in tasks and n in spec]
    if not names: return None
    ln = lambda k: sum(spec[n]["learned"][k] for n in names)
    lk = lambda k: sum(spec[n]["lookup"][k] for n in names)
    out = sum(tasks[n]["output_tokens"] for n in names); ds = sum(tasks[n]["decode_s"] for n in names)
    st = sum(tasks[n]["metrics_delta"]["batch_steps"] for n in names)
    dp = sum(tasks[n]["metrics_delta"].get("draft_proposed", 0) for n in names)
    return dict(acc_lr=ln("accepted") / ln("rounds"), prop_lr=ln("proposed") / ln("rounds"),
                acc_step=(ln("accepted") + lk("accepted")) / st, tps=out / st, step_ms=1000 * ds / st,
                tok_s=out / ds, rows=1 + dp / st, out=out, steps=st, lr=ln("rounds"), lkr=lk("rounds"),
                sha={n: tasks[n]["sha256"][:12] for n in names})
if __name__ == "__main__":
    print("| file | half | acc/learned round | prop/learned round | acc/step | tokens/step | step ms | rows/step | tok/s | out tok | steps | learned/lookup rounds | sha |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for p in sys.argv[1:]:
        t, s = load(p)
        for h, names in HALVES.items():
            r = half(t, s, names)
            if r: print(f"| {pathlib.Path(p).parent.name}/{pathlib.Path(p).stem} | {h} | {r['acc_lr']:.3f} | {r['prop_lr']:.3f} | {r['acc_step']:.3f} | {r['tps']:.3f} | {r['step_ms']:.2f} | {r['rows']:.3f} | {r['tok_s']:.1f} | {r['out']} | {r['steps']} | {r['lr']}/{r['lkr']} | {' '.join(r['sha'].values())} |")
