"""combine.py: per boot x DRAFT_TEMP x seed, halves A+B combined (sums of rounds/steps/tokens/seconds)."""
import sys, pathlib
sys.path.insert(0, "/tmp/session-i")
from analyze import load, HALVES
S = pathlib.Path("/home/theo/llm/white-whale/benchmarks/results/agents/session-i-20261211")
H = pathlib.Path("/home/theo/llm/white-whale/benchmarks/results/agents/session-h-20261211/part2")
def agg(files):
    tot = dict(acc=0, prop=0, lr=0, lka=0, steps=0, out=0, ds=0)
    for f in files:
        t, s = load(f)
        for n in t:
            if n not in s: continue
            tot["acc"] += s[n]["learned"]["accepted"]; tot["prop"] += s[n]["learned"]["proposed"]; tot["lr"] += s[n]["learned"]["rounds"]
            tot["lka"] += s[n]["lookup"]["accepted"]
            tot["steps"] += t[n]["metrics_delta"]["batch_steps"]; tot["out"] += t[n]["output_tokens"]; tot["ds"] += t[n]["decode_s"]
    return dict(acc_lr=tot["acc"] / tot["lr"], prop_lr=tot["prop"] / tot["lr"], acc_step=(tot["acc"] + tot["lka"]) / tot["steps"],
                tps=tot["out"] / tot["steps"], step_ms=1000 * tot["ds"] / tot["steps"], tok_s=tot["out"] / tot["ds"], out=tot["out"])
rows = []
for boot in ("R5", "C5"):
    for dt in ("1", "07"):
        for seed in ("1000", "20261210"):
            fs = [S / boot / "runs" / f"t1-{h}-s{seed}-dt{dt}.jsonl" for h in "AB"]
            if all(f.exists() for f in fs):
                try: rows.append((boot, "1.0" if dt == "1" else "0.7", seed, agg(fs)))
                except Exception as e: print(boot, dt, seed, "incomplete", e)
    g = S / boot / "runs" / "greedy-A.jsonl"
    rows.append((boot, "T=0 half A", "-", agg([g])))
for arm in ("K5", "P"):
    for seed in ("1000", "20261210"):
        rows.append(("H " + arm, "1.0 (full set)", seed, agg([H / arm / f"p1-s{seed}.jsonl"])))
print("| Boot | DRAFT_TEMP | seed | acc / learned round | prop / learned round | acc / step | tokens / step | step ms | tok/s | out tokens |")
print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
for b, dt, sd, r in rows:
    print(f"| {b} | {dt} | {sd} | {r['acc_lr']:.3f} | {r['prop_lr']:.2f} | {r['acc_step']:.3f} | {r['tps']:.3f} | {r['step_ms']:.2f} | {r['tok_s']:.1f} | {r['out']} |")
