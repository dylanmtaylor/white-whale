#!/usr/bin/env python3
"""Tables for the decode matrix (C1-C6 x context, White Whale against vLLM, two runs per engine).

Input: one directory with `decode.sh` outputs named <run>-<ctx>-c<N>.jsonl (measured waves; the first wave of each
file is the warm-up and is skipped) and <run>-<ctx>-prime.jsonl (the untimed cold wave), as the decode-matrix session
writes them (`decode.sh <run>-<ctx>` with CLIENTS="1 2 3 4 5 6" DISTINCT=1 PRIME=1).

Per cell and run:
  - aggregate tok/s = mean over the measured waves of edit_scaling.py's shared_tok_s: (generated tokens - one first
    token per client) / (last client's last byte - first client's first token);
  - per-client tok/s = mean over the measured waves and clients of (tokens - 1) / (that client's last byte - its
    first token); the slowest client's is reported too;
  - warm first token = median over the measured waves and clients of first token - request start.
Δ % = (White Whale mean - vLLM mean) / vLLM mean.

Usage: decode_matrix.py DIR [--native N1,N2] [--vllm V1,V2] [--contexts 4k,25k,32k,128k,400k] [--clients 1,2,3,4,5,6]
       [--json OUT.json]
"""
import argparse
import json
from pathlib import Path
from statistics import mean, median


def load(path):
    """Records of one decode.sh JSONL file (lines that are not JSON objects are ignored); [] when missing."""
    p = Path(path)
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def client_rate(row):
    """Per-client decode tok/s of one row (edit_scaling.py writes client_tok_s; older rows are recomputed)."""
    if "client_tok_s" in row:
        return row["client_tok_s"]
    span = row["end_s"] - row["first_s"]
    return (row["usage"]["completion_tokens"] - 1) / span if span > 0 else None


def cell(records):
    """Summary of one cell (one run, one context, one client count) from its JSONL records, or None."""
    waves = [r for r in records if not r.get("warmup") and "shared_tok_s" in r]
    if not waves:
        return None
    rows = [x for w in waves for x in w["rows"]]
    rates = [client_rate(x) for x in rows]
    per_wave_min = [min(client_rate(x) for x in w["rows"]) for w in waves]
    return dict(
        waves=len(waves),
        agg=mean(w["shared_tok_s"] for w in waves),
        agg_waves=[w["shared_tok_s"] for w in waves],
        client=mean(rates),
        client_min=mean(per_wave_min),
        ttft=median(x["first_s"] - x["began_s"] for x in rows),
        prompt_tokens=sorted({x["usage"]["prompt_tokens"] for x in rows}),
        completion_tokens=sorted({x["usage"]["completion_tokens"] for x in rows}),
        reasoning_tokens=mean((x["usage"].get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
                              for x in rows),
        overlap_s=mean(w["overlap_s"] for w in waves),
        first_spread_s=mean(max(x["first_s"] for x in w["rows"]) - min(x["first_s"] for x in w["rows"])
                            for w in waves),
    )


def prime(records):
    """The untimed cold wave: prompt tokens per client and the last client's first token (s)."""
    if not records:
        return None
    rows = records[0]["rows"]
    return dict(clients=len(rows), prompt_tokens=sorted({x["usage"]["prompt_tokens"] for x in rows}),
                last_first_s=max(x["first_s"] for x in rows), first_first_s=min(x["first_s"] for x in rows))


def collect(root, runs, contexts, clients):
    """{run: {ctx: {"cells": {c: cell|None}, "prime": prime|None}}}"""
    root = Path(root)
    data = {}
    for run in runs:
        data[run] = {}
        for ctx in contexts:
            data[run][ctx] = dict(
                cells={c: cell(load(root / f"{run}-{ctx}-c{c}.jsonl")) for c in clients},
                prime=prime(load(root / f"{run}-{ctx}-prime.jsonl")))
    return data


def mean_of(data, runs, ctx, c, field):
    vals = [data[r][ctx]["cells"][c][field] for r in runs if data[r][ctx]["cells"][c]]
    return mean(vals) if vals else None


def delta(a, b):
    return None if a is None or b is None or not b else 100.0 * (a - b) / b


def fmt(v, digits=1):
    if v is None:
        return "n/a"
    return f"{v:,.{digits}f}"


def fmt_delta(d):
    return "n/a" if d is None else f"{d:+.1f} %"


def run_vals(data, runs, ctx, c, field):
    return " / ".join(fmt(data[r][ctx]["cells"][c][field]) if data[r][ctx]["cells"][c] else "n/a" for r in runs)


def headline(data, native, vllm, contexts, clients, labels):
    """Rows = contexts, columns = C1..Cn, cell = White Whale / vLLM aggregate tok/s (means of the runs)."""
    out = ["| Context | " + " | ".join(f"C{c}" for c in clients) + " |",
           "|---|" + "---:|" * len(clients)]
    for ctx in contexts:
        cells = []
        for c in clients:
            a, b = mean_of(data, native, ctx, c, "agg"), mean_of(data, vllm, ctx, c, "agg")
            cells.append(f"{fmt(a, 0)} / {fmt(b, 0)}")
        out.append(f"| {labels.get(ctx, ctx)} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def full(data, native, vllm, contexts, clients, field, labels):
    """One row per (context, C): both runs, mean per engine, Δ %."""
    nn, vv = "/".join(native), "/".join(vllm)
    out = [f"| Context | C | White Whale {nn} | WW mean | vLLM {vv} | vLLM mean | Δ % |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for ctx in contexts:
        for c in clients:
            a, b = mean_of(data, native, ctx, c, field), mean_of(data, vllm, ctx, c, field)
            out.append(f"| {labels.get(ctx, ctx)} | {c} | {run_vals(data, native, ctx, c, field)} | **{fmt(a)}** | "
                       f"{run_vals(data, vllm, ctx, c, field)} | **{fmt(b)}** | {fmt_delta(delta(a, b))} |")
    return "\n".join(out)


def tokens_table(data, native, vllm, contexts, clients, labels):
    """Prompt tokens per client (as each engine reported them), cold prime last first token, warm first token."""
    out = ["| Context | Prompt tokens per client, White Whale | vLLM | Cold prime, last first token (s), "
           "White Whale runs | vLLM runs | Warm first token, median over C1–C6 (s), White Whale | vLLM |",
           "|---|---|---|---:|---:|---:|---:|"]
    for ctx in contexts:
        def toks(runs):
            s = set()
            for r in runs:
                for c in clients:
                    cl = data[r][ctx]["cells"][c]
                    if cl:
                        s.update(cl["prompt_tokens"])
                p = data[r][ctx]["prime"]
                if p:
                    s.update(p["prompt_tokens"])
            if not s:
                return "n/a"
            return f"{min(s):,}" if min(s) == max(s) else f"{min(s):,}–{max(s):,}"

        def primes(runs):
            return " / ".join(fmt(data[r][ctx]["prime"]["last_first_s"]) if data[r][ctx]["prime"] else "n/a"
                              for r in runs)

        def warm(runs):
            vals = [data[r][ctx]["cells"][c]["ttft"] for r in runs for c in clients if data[r][ctx]["cells"][c]]
            return fmt(median(vals), 2) if vals else "n/a"
        out.append(f"| {labels.get(ctx, ctx)} | {toks(native)} | {toks(vllm)} | {primes(native)} | {primes(vllm)} | "
                   f"{warm(native)} | {warm(vllm)} |")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir")
    ap.add_argument("--native", default="N1,N2")
    ap.add_argument("--vllm", default="V1,V2")
    ap.add_argument("--contexts", default="4k,25k,32k,128k,400k")
    ap.add_argument("--clients", default="1,2,3,4,5,6")
    ap.add_argument("--labels", default="", help="ctx=label pairs, comma-separated (e.g. 4k=4.1k)")
    ap.add_argument("--json", help="also write the collected cells here")
    a = ap.parse_args(argv)
    native, vllm = a.native.split(","), a.vllm.split(",")
    contexts = a.contexts.split(",")
    clients = [int(c) for c in a.clients.split(",")]
    labels = dict(p.split("=", 1) for p in a.labels.split(",") if "=" in p)
    data = collect(a.dir, native + vllm, contexts, clients)
    if a.json:
        Path(a.json).write_text(json.dumps(data, indent=1, default=str))
    print("## Aggregate decode tok/s, White Whale / vLLM (mean of the runs)\n")
    print(headline(data, native, vllm, contexts, clients, labels))
    print("\n## Aggregate decode tok/s per run\n")
    print(full(data, native, vllm, contexts, clients, "agg", labels))
    print("\n## Per-client decode tok/s (mean over clients and measured waves)\n")
    print(full(data, native, vllm, contexts, clients, "client", labels))
    print("\n## Slowest client per wave, per-client decode tok/s\n")
    print(full(data, native, vllm, contexts, clients, "client_min", labels))
    print("\n## Prompt sizes and first tokens\n")
    print(tokens_table(data, native, vllm, contexts, clients, labels))
    missing = [f"{r}-{ctx}-c{c}" for r in native + vllm for ctx in contexts for c in clients
               if not data[r][ctx]["cells"][c]]
    waves = sorted({data[r][ctx]["cells"][c]["waves"] for r in native + vllm for ctx in contexts for c in clients
                    if data[r][ctx]["cells"][c]})
    print(f"\nMeasured waves per cell: {waves}; missing cells: {missing or 'none'}")


if __name__ == "__main__":
    main()
