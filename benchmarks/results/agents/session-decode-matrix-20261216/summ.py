#!/usr/bin/env python3
"""Session decode-matrix extras beside analysis/decode_matrix.py: per run the page-cache residency of the Engram
shards at each stage, GPU power / SM clock while busy, the requested-function check, reasoning tokens per context,
output identity across the two runs of each engine. Usage: summ.py RUN... (e.g. N1 N2 V1 V1b V2)."""
import json
import re
import sys
from pathlib import Path
from statistics import mean, median

R = Path(__file__).resolve().parent / "runs"
CTX = ["4k", "25k", "32k", "128k", "400k"]


def meta(run):
    return (R / f"{run}.meta").read_text() if (R / f"{run}.meta").exists() else ""


def rows(run, ctx, c):
    p = R / f"{run}-{ctx}-c{c}.jsonl"
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text().splitlines() if x.startswith("{")]


def residency(run):
    m = meta(run)
    return {k: v for k, v in re.findall(r"engram_resident_(\S+)=(\S+)", m)}


def smi(run):
    p = R / f"{run}.smi.csv"
    if not p.exists():
        return None
    pw, clk = [], []
    for line in p.read_text().splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) < 8:
            continue
        try:
            w = float(f[2].split()[0]); c = float(f[3].split()[0]); u = float(f[7].split()[0])
        except (ValueError, IndexError):
            continue
        pw.append(w)
        if u >= 50:
            clk.append(c)
    return dict(peak_w=max(pw) if pw else None, median_busy_sm_mhz=median(clk) if clk else None)


def main(runs):
    print("## Page cache (share of both Engram shards resident)\n")
    stages = ["serving", "warm"] + [f"ctx-{c}" for c in CTX] + ["final"]
    print("| Run | " + " | ".join(stages) + " | Shard read (s) |")
    print("|---|" + "---:|" * (len(stages) + 1))
    for r in runs:
        res = residency(r)
        rd = re.search(r"engram_read_s=(\S+)", meta(r))
        read = f"{float(rd.group(1)):.1f}" if rd else "n/a"
        print(f"| {r} | " + " | ".join(res.get(s, "n/a") for s in stages) + f" | {read} |")
    print("\n## GPUs 1 and 2 (5 s samples)\n")
    print("| Run | Peak power (W) | Median SM clock while utilisation ≥ 50 % (MHz) |")
    print("|---|---:|---:|")
    for r in runs:
        s = smi(r)
        if s:
            print(f"| {r} | {s['peak_w']:.0f} | {s['median_busy_sm_mhz']:.0f} |")
    print("\n## Reasoning tokens per request (mean over measured waves, C1–C6) and requested-function check\n")
    print("| Run | " + " | ".join(CTX) + " | Rows without the requested function |")
    print("|---|" + "---:|" * len(CTX) + "---:|")
    for r in runs:
        cells, miss, total = [], 0, 0
        for ctx in CTX:
            vals = []
            for c in range(1, 7):
                for w in rows(r, ctx, c):
                    for x in w["rows"]:
                        total += 1
                        miss += not x["first_function_present"]
                        if not w.get("warmup"):
                            vals.append((x["usage"].get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
            cells.append(f"{mean(vals):.0f}" if vals else "n/a")
        print(f"| {r} | " + " | ".join(cells) + f" | {miss} of {total} |")
    print("\n## Output identity between runs (content + reasoning hashes, every wave incl. warm-up)\n")
    pairs = [(a, b) for a, b in [("N1", "N2"), ("V1", "V2"), ("V1b", "V2"), ("V1", "V1b")] if a in runs and b in runs]
    for a, b in pairs:
        same = n = 0
        for ctx in CTX:
            for c in range(1, 7):
                for wa, wb in zip(rows(a, ctx, c), rows(b, ctx, c)):
                    for x, y in zip(wa["rows"], wb["rows"]):
                        n += 1
                        same += (x["content_sha256"], x["reasoning_sha256"]) == (y["content_sha256"], y["reasoning_sha256"])
        print(f"- {a} = {b}: {same} of {n} rows identical")
    print("\n## Fault lines per run\n")
    for r in runs:
        m = meta(r)
        keys = ("xid_before", "xid_after", "fatal_lines", "out_of_memory_lines", "moe_oom_retry_lines", "exhausted",
                "request_error_lines", "preempt_lines", "client_failures", "hang")
        vals = {k: v for k, v in re.findall(r"(\w+)=(\S+)", m) if k in keys}
        inc = re.findall(r"ctx_(\S+)_incomplete", m)
        print(f"- {r}: " + ", ".join(f"{k} {vals.get(k, 'n/a')}" for k in keys) + (f"; incomplete cells {inc}" if inc else ""))


if __name__ == "__main__":
    main(sys.argv[1:] or ["N1", "N2", "V1", "V2"])
