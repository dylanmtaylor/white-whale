"""t1_table.py RUNS_DIR: session M T = 1 planning table, one row per (seed, arm position): halves A + B combined.
tok/s = output tokens / decode s (task records); step ms = decode s / delta batch_steps; rows/step = 1 + delta
draft_proposed / delta batch_steps (/metrics before/after each half); shas per task."""
import json
import re
import sys
from pathlib import Path

D = Path(sys.argv[1])
tags = sorted({m.group(1) for p in D.glob("t1-[AB]-*.jsonl") if (m := re.match(r"t1-[AB]-(.*)\.jsonl", p.name))},
              key=lambda t: (t.split("-")[0], int(t.split("-")[1])))
print("| seed | # | arm | tok/s | step ms | rows/step | tokens/step | accepted/step | out tokens | shas (A, B) |")
print("|---|---:|---|---:|---:|---:|---:|---:|---:|---|")
for tag in tags:
    out = ds = steps = prop = acc = 0
    shas = []
    ok = True
    for h in "AB":
        f = D / f"t1-{h}-{tag}.jsonl"
        mb, ma = D / f"metrics-t1-{h}-{tag}-before.json", D / f"metrics-t1-{h}-{tag}-after.json"
        if not (f.exists() and ma.exists() and ma.stat().st_size):
            ok = False
            continue
        L = [json.loads(x) for x in open(f) if x.strip()]
        tasks = [x for x in L if "task" in x and "sha256" in x and not x.get("summary")]
        out += sum(t["output_tokens"] for t in tasks)
        ds += sum(t["decode_s"] for t in tasks)
        a, b = json.load(open(mb)), json.load(open(ma))
        steps += b["batch_steps"] - a["batch_steps"]
        prop += b["draft_proposed"] - a["draft_proposed"]
        acc += b["draft_accepted"] - a["draft_accepted"]
        shas.append(" ".join(t["sha256"][:12] for t in tasks))
    if not ok or not steps:
        print(f"| {tag} | incomplete |")
        continue
    seed, i, arm = tag.split("-", 2)
    print(f"| {seed[1:]} | {i} | {arm} | {out / ds:.1f} | {1000 * ds / steps:.3f} | {1 + prop / steps:.3f} | "
          f"{out / steps:.3f} | {acc / steps:.3f} | {out} | {' / '.join(shas)} |")
