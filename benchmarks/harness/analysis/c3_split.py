#!/usr/bin/env python3
"""Split a multi-client app_build.py run into the parts of the C3 gap (CPU only).

Per run (docs/notes/multi-session-c3-2026-12-11.md, plans/c3-runtime-bracket.md):
  - per-client decode tok/s (app_build's per-task decode_tok_s folded by decode seconds) and per-task hash prefixes;
  - prefill overlap: share of each client's decode time during which another client is between `began` and its first
    token (10 ms grid, session D's method), own TTFT mean, computed prompt rows per request;
  - learned rounds from the engine's `speculative source=` lines, split solo / multi: proposed and accepted per round,
    tokens per round (1 + accepted);
  - step per client = tokens per round / per-client tok/s, and the same with the overlap removed at 1.2x its share
    (session D: overlapped clients lose ~1.2x their overlap share);
  - `step-timing` windows with >= 2.5 sessions (WW_STEP_TIMING=1): draft / forward / finish ms, drafted positions;
  - /metrics deltas: batch_steps, generated_tokens, draft_proposed / draft_accepted -> verify rows per step.

  c3_split.py BOOT_DIR LABEL [LABEL ...]   turn_ttft.sh layout: <boot>/<label>.jsonl, <label>.engine.log.gz,
                                           <label>.metrics-before.json, <label>.metrics-after.json
  c3_split.py --jsonl RUN.jsonl [--log LOG] [--m0 M0.json --m1 M1.json] [--label L]   any other layout
  add --json for one JSON object per run.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from datetime import datetime
from pathlib import Path

DT = 0.01
OVERLAP_COST = 1.2
SPEC = re.compile(r"^(\S+) speculative source=(\w+) (.*)$")
FIELD = re.compile(r"(\w+)=(\S+)")
STEP_TIMING = re.compile(
    r"step-timing steps=(\d+) sessions=([\d.]+) base_rows=([\d.]+) draft_width=([\d.]+) "
    r"draft_ms=([\d.]+) forward_ms=([\d.]+) finish_ms=([\d.]+)")


def opened(path: Path):
    return gzip.open(path, "rt", errors="replace") if str(path).endswith(".gz") else open(path, errors="replace")


def ts(text: str) -> float:
    return datetime.fromisoformat(text[:26].rstrip("Z") + "+00:00").timestamp()


def load_run(path: Path) -> list[dict]:
    tasks = []
    for line in open(path):
        d = json.loads(line)
        if "task" in d and "rows" in d:
            tasks.append(d)
    return tasks


def overlap(tasks: list[dict]) -> dict:
    rows = []
    for t in tasks:
        c = t.get("client", 0)
        for r in t["rows"]:
            b, f, e = r["began"], r.get("ttft_s") or 0.0, r["end"]
            restored = r.get("restored") or r.get("cached_tokens") or 0
            rows.append({"client": c, "pre": (b, b + f), "dec": (b + f, e), "ttft": f,
                         "computed": r["prompt_tokens"] - restored if r.get("restored") is not None
                         or r.get("cached_tokens") is not None else None})
    clients = sorted({r["client"] for r in rows})
    out = {}
    for c in clients:
        other_pre = [r["pre"] for r in rows if r["client"] != c]
        dec = ov = 0.0
        for r in rows:
            if r["client"] != c:
                continue
            a, b = r["dec"]
            n = max(int((b - a) / DT), 0)
            hit = sum(1 for i in range(n) if any(p0 <= a + i * DT < p1 for p0, p1 in other_pre))
            dec += b - a
            ov += hit * DT
        mine = [r for r in rows if r["client"] == c]
        comp = [r["computed"] for r in mine if r["computed"] is not None]
        out[c] = {"overlap_share": ov / dec if dec else 0.0, "requests": len(mine),
                  "ttft_mean_s": sum(r["ttft"] for r in mine) / len(mine) if mine else 0.0,
                  "computed_rows_mean": sum(comp) / len(comp) if comp else None}
    return out


def per_client(tasks: list[dict]) -> dict:
    out: dict = {}
    for t in tasks:
        c = t.get("client", 0)
        o = out.setdefault(c, {"decode_s": 0.0, "tokens": 0.0, "hashes": {}})
        o["decode_s"] += t["decode_s"]
        o["tokens"] += t["decode_tok_s"] * t["decode_s"]
        o["hashes"][t["task"]] = t["sha256"][:6]
    for o in out.values():
        o["tok_s"] = o["tokens"] / o["decode_s"] if o["decode_s"] else 0.0
    return out


def spec_split(log: Path, t0: float, t1: float) -> dict:
    learned: dict = {}
    lookup: dict = {}
    timing = []
    with opened(log) as fh:
        for line in fh:
            s = STEP_TIMING.search(line)
            if s:
                v = [float(x) for x in s.groups()]
                if v[1] >= 2.5:
                    timing.append(v)
                continue
            m = SPEC.match(line)
            if not m:
                continue
            when = ts(m.group(1))
            if when < t0 - 2 or when > t1 + 5:
                continue
            tgt = learned if m.group(2) == "learned" else lookup
            # `WW_SPEC_SAMPLING=1` appends ` spec_sampling steps= proposed= accepted= ...`: count the round
            # fields once.
            for k, v in FIELD.findall(m.group(3).split(" spec_sampling")[0]):
                if k == "solo_width":
                    continue
                try:
                    tgt[k] = tgt.get(k, 0) + int(v)
                except ValueError:
                    pass
    r, p, a = (learned.get(k, 0) for k in ("rounds", "proposed", "accepted"))
    sr, sp, sa = (learned.get(k, 0) for k in ("solo_rounds", "solo_proposed", "solo_accepted"))
    mr, mp, ma = r - sr, p - sp, a - sa
    out = {"learned_rounds": r, "multi_share": mr / r if r else 0.0,
           "proposed_per_round": p / r if r else 0.0, "accepted_per_round": a / r if r else 0.0,
           "multi_proposed_per_round": mp / mr if mr else 0.0, "multi_accepted_per_round": ma / mr if mr else 0.0,
           "solo_proposed_per_round": sp / sr if sr else 0.0, "solo_accepted_per_round": sa / sr if sr else 0.0,
           "lookup_rounds": lookup.get("rounds", 0)}
    if timing:
        w = sum(v[0] for v in timing)
        avg = [sum(v[0] * v[i] for v in timing) / w for i in range(1, 7)]
        out["step_timing_ge2.5"] = {"windows": len(timing), "sessions": avg[0], "base_rows": avg[1],
                                    "draft_width": avg[2], "draft_ms": avg[3], "forward_ms": avg[4],
                                    "finish_ms": avg[5], "step_ms": avg[3] + avg[4] + avg[5]}
    return out


def metrics_delta(m0: Path, m1: Path) -> dict:
    a, b = json.load(open(m0)), json.load(open(m1))
    d = {k: (b.get(k) or 0) - (a.get(k) or 0)
         for k in ("batch_steps", "generated_tokens", "draft_proposed", "draft_accepted", "multi_decode_steps")}
    if d["batch_steps"]:
        d["tokens_per_batch_step"] = d["generated_tokens"] / d["batch_steps"]
        rounds = d["generated_tokens"] - d["draft_accepted"]
        d["verify_rows_per_batch_step"] = (rounds + d["draft_proposed"]) / d["batch_steps"]
        d["sessions_per_batch_step"] = rounds / d["batch_steps"]
    return d


def analyse(label: str, jsonl: Path, log: Path | None, m0: Path | None, m1: Path | None) -> dict:
    tasks = load_run(jsonl)
    if not tasks:
        raise SystemExit(f"{jsonl}: no task records")
    pc = per_client(tasks)
    ov = overlap(tasks)
    res: dict = {"label": label, "clients": {}}
    t0 = min(t["t0"] for t in tasks)
    t1 = max(t["t1"] for t in tasks)
    sp = spec_split(log, t0, t1) if log and log.exists() else {}
    res["spec"] = sp
    tok_round = 1 + sp["accepted_per_round"] if sp.get("learned_rounds") else None
    for c in sorted(pc):
        o = dict(pc[c])
        o.update(ov.get(c, {}))
        if tok_round:
            o["step_ms"] = 1000.0 * tok_round / o["tok_s"] if o["tok_s"] else None
            o["step_ms_no_overlap"] = (o["step_ms"] * (1 - OVERLAP_COST * o["overlap_share"])
                                       if o["step_ms"] else None)
        res["clients"][c] = o
    rates = [o["tok_s"] for o in res["clients"].values()]
    res["per_client_mean_tok_s"] = sum(rates) / len(rates)
    res["overlap_share_mean"] = sum(o["overlap_share"] for o in res["clients"].values()) / len(rates)
    if m0 and m1 and m0.exists() and m1.exists():
        res["metrics"] = metrics_delta(m0, m1)
    return res


def show(r: dict) -> None:
    print(f"== {r['label']}: per-client mean {r['per_client_mean_tok_s']:.1f} tok/s, "
          f"others prefilling {100 * r['overlap_share_mean']:.1f} % of decode time")
    for c, o in r["clients"].items():
        comp = o.get("computed_rows_mean")
        step = o.get("step_ms")
        print(f"  client {c}: {o['tok_s']:.1f} tok/s, overlap {100 * o['overlap_share']:.1f} %, TTFT mean "
              f"{o['ttft_mean_s']:.2f} s over {o['requests']} requests, computed rows/request "
              f"{comp if comp is None else round(comp)}"
              + (f", step {step:.2f} ms ({o['step_ms_no_overlap']:.2f} without overlap)" if step else "")
              + "  " + " ".join(f"{k}:{v}" for k, v in sorted(o["hashes"].items())))
    sp = r.get("spec") or {}
    if sp.get("learned_rounds"):
        print(f"  learned rounds {sp['learned_rounds']} (multi {100 * sp['multi_share']:.1f} %): "
              f"proposed / accepted per round {sp['proposed_per_round']:.3f} / {sp['accepted_per_round']:.3f}; "
              f"multi {sp['multi_proposed_per_round']:.3f} / {sp['multi_accepted_per_round']:.3f}; "
              f"solo {sp['solo_proposed_per_round']:.3f} / {sp['solo_accepted_per_round']:.3f}")
    st = sp.get("step_timing_ge2.5")
    if st:
        print(f"  step-timing (>= 2.5 sessions, {st['windows']} windows): sessions {st['sessions']:.2f}, "
              f"drafted {st['draft_width']:.1f}, draft {st['draft_ms']:.2f} + forward {st['forward_ms']:.2f} + "
              f"finish {st['finish_ms']:.2f} = {st['step_ms']:.2f} ms")
    m = r.get("metrics")
    if m and m.get("batch_steps"):
        print(f"  /metrics: {m['batch_steps']} batch steps, {m['sessions_per_batch_step']:.2f} sessions and "
              f"{m['verify_rows_per_batch_step']:.2f} verify rows per step, {m['tokens_per_batch_step']:.2f} tokens "
              f"per step")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("boot", nargs="?", type=Path)
    ap.add_argument("labels", nargs="*")
    ap.add_argument("--jsonl", type=Path)
    ap.add_argument("--log", type=Path)
    ap.add_argument("--m0", type=Path)
    ap.add_argument("--m1", type=Path)
    ap.add_argument("--label", default="run")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    runs = []
    if a.jsonl:
        runs.append(analyse(a.label, a.jsonl, a.log, a.m0, a.m1))
    elif a.boot and a.labels:
        for lab in a.labels:
            d = a.boot
            runs.append(analyse(lab, d / f"{lab}.jsonl", d / f"{lab}.engine.log.gz",
                                d / f"{lab}.metrics-before.json", d / f"{lab}.metrics-after.json"))
    else:
        ap.error("give BOOT_DIR LABEL... or --jsonl")
    for r in runs:
        if a.json:
            print(json.dumps(r, sort_keys=True))
        else:
            show(r)
    return 0


if __name__ == "__main__":
    sys.exit(main())
