#!/usr/bin/env python3
"""Build a cold-expert plan (WW_COLD_PLAN) from one or more WW_EXPERT_STATS files.

usage: make_plan.py <stats[:weight]> [<stats[:weight]> ...] <cold experts>
                    [--decode-weight W] [--draft-budget-mib M] [--out plan.json] [--json]
       make_plan.py --base plan.json <stats[:weight]> [...] [--draft-budget-mib M] [--out plan.json]

Each (layer, expert) gets a score per stats file: W * decode count + prompt count (decode
tokens are latency-critical and per token; prompt chunks touch nearly every expert). The
lowest-scored `cold experts` are cold; every other expert is the hot set `WW_HOT_PIN=1` pins.

- One file: the raw score, exactly as before (plans/cold-local.json is this tool on the
  2026-11-29 coding stats with 4900 cold experts).
- Several files: each file's scores are divided by that file's total score before the
  weighted sum, so `coding.json:1 planning.json:1` gives the two workloads equal say however
  long each recording ran. A missing weight is 1.

Ties break by (layer, expert), so the same inputs always give the same plan. The output has
the shape the engine loads, {"cold": {"<layer>": [expert ids]}}, plus "source", "inputs" and
"summary" fields the engine ignores. Recipe: docs/notes/planning-gap-round2-2026-12-13.md
(section "g1 and g2 built").

Draft list (optional, docs/notes/pinned-draft-experts-2026-12-15.md): stats files written since
2026-12-15 also hold "draft_misses", the drafter slot uploads per (drafter stage, expert). The
most-missed drafter experts, as many as fit in --draft-budget-mib of pinned host RAM (13,315,584
bytes each; default 0 = no draft list; 1626 MiB = 128 experts is the measured lever's size),
become {"draft": {"<stage>": [ids]}};
only experts with at least one miss are listed. Several files are normalised and weighted as
above. Inputs without "draft_misses" give no draft list (the plan is as before).

--base PLAN keeps that plan's "cold" lists (and its other fields) verbatim and only adds the
draft list from the stats files; no cold count is given then.
"""
import argparse
import json
import math
import sys

LAYERS = 40
EXPERTS = 384
DRAFT_STAGES = 3
DRAFT_EXPERTS = 128
SLOT_BYTES = 3 * (5120 * 2304 * 3 // 8 + 2 * (5120 + 2304))  # src/moe.rs SLOT_BYTES
DRAFT_BUDGET_MIB = 1626  # 128 drafter experts (lever C, docs/notes/pcie-nvme-bandwidth-audit-2026-12-13.md)
# The default --draft-budget-mib: no draft list unless asked, until a GPU bracket promotes the lever
# (review 2026-12-15, B1: docs/notes/review-transient-floor-and-draft-pinned-2026-12-15.md).
DRAFT_BUDGET_DEFAULT_MIB = 0


def device(layer, expert):
    """The GPU that holds a hot expert: layers 0-19 are owned by device 0, 20-39 by device 1;
    the owner keeps the even experts and the peer the odd ones (src/moe.rs `on_primary`)."""
    owner = 0 if layer < 20 else 1
    return owner if expert % 2 == 0 else 1 - owner


def load_stats(path):
    with open(path) as f:
        d = json.load(f)
    if d.get("layers") != LAYERS or d.get("experts") != EXPERTS:
        raise ValueError(f"{path}: expected {LAYERS} layers x {EXPERTS} experts")
    for kind in ("decode", "prompt"):
        rows = d.get(kind)
        if not isinstance(rows, list) or len(rows) != LAYERS or any(len(r) != EXPERTS for r in rows):
            raise ValueError(f"{path}: {kind} must be {LAYERS} rows of {EXPERTS} counts")
    if "draft_misses" in d:
        rows = d["draft_misses"]
        if (not isinstance(rows, list) or len(rows) != DRAFT_STAGES
                or any(not isinstance(r, list) or len(r) != DRAFT_EXPERTS for r in rows)):
            raise ValueError(f"{path}: draft_misses must be {DRAFT_STAGES} rows of {DRAFT_EXPERTS} counts")
    return d


def draft_experts_for_budget(budget_mib):
    """Drafter experts whose pinned copies fit in `budget_mib` MiB."""
    if not (budget_mib >= 0 and math.isfinite(budget_mib)):
        raise ValueError("the draft budget must be finite and >= 0")
    return int(budget_mib * (1 << 20)) // SLOT_BYTES


def draft_list(inputs, n):
    """inputs: [(stats, weight)] -> {"<stage>": [ids]}: the `n` most-missed drafter experts (ties by
    stage, expert), only those with a miss; None when no input records drafter misses or n is 0."""
    recorded = [(s, w) for s, w in inputs if "draft_misses" in s]
    if n <= 0 or not recorded:
        return None
    score = {(st, e): 0.0 for st in range(DRAFT_STAGES) for e in range(DRAFT_EXPERTS)}
    for stats, weight in recorded:
        rows = stats["draft_misses"]
        total = sum(map(sum, rows)) if len(recorded) > 1 else 1.0
        if total <= 0:
            continue
        for st in range(DRAFT_STAGES):
            for e in range(DRAFT_EXPERTS):
                score[(st, e)] += weight * rows[st][e] / total
    ranked = sorted((k for k in score if score[k] > 0), key=lambda k: (-score[k], k[0], k[1]))[:n]
    out = {}
    for st, e in sorted(ranked):
        out.setdefault(str(st), []).append(e)
    return out


def draft_summary(draft, named_stats):
    """Listed experts, their pinned bytes, and each input's share of drafter misses they cover."""
    keys = {(int(st), e) for st, ids in (draft or {}).items() for e in ids}
    s = {"experts": len(keys), "bytes": len(keys) * SLOT_BYTES, "inputs": {}}
    for name, stats in named_stats:
        rows = stats.get("draft_misses")
        if rows is None:
            continue
        total = sum(map(sum, rows))
        s["inputs"][name] = {"draft_misses": total,
                             "covered_share": round(sum(rows[st][e] for st, e in keys) / total, 5) if total else 0.0}
    return s


def parse_input(text):
    """'path' or 'path:weight' -> (path, weight)."""
    path, sep, weight = text.rpartition(":")
    if sep and path:
        try:
            w = float(weight)
        except ValueError:
            return text, 1.0
        if not (w >= 0 and math.isfinite(w)):
            raise ValueError(f"{text}: the weight must be finite and >= 0")
        return path, w
    return text, 1.0


def scores(inputs, decode_weight):
    """inputs: [(stats, weight)] -> {(layer, expert): score}."""
    out = {(l, e): 0.0 for l in range(LAYERS) for e in range(EXPERTS)}
    if inputs and not any(w > 0 for _, w in inputs):
        raise ValueError("at least one stats file needs a weight > 0")
    for stats, weight in inputs:
        raw = {(l, e): decode_weight * stats["decode"][l][e] + stats["prompt"][l][e]
               for l in range(LAYERS) for e in range(EXPERTS)}
        total = sum(raw.values()) if len(inputs) > 1 else 1.0
        if total <= 0:
            continue
        for k, v in raw.items():
            out[k] += weight * v / total
    return out


def cold_set(score, cold):
    if not 0 < cold < LAYERS * EXPERTS:
        raise ValueError(f"cold experts must be in 1..{LAYERS * EXPERTS - 1}")
    order = sorted(score, key=lambda k: (score[k], k[0], k[1]))
    return set(order[:cold])


def plan_json(cold):
    out = {}
    for l, e in sorted(cold):
        out.setdefault(str(l), []).append(e)
    return out


def share(stats, cold, kind):
    total = sum(sum(r) for r in stats[kind])
    return sum(stats[kind][l][e] for l, e in cold) / total if total else 0.0


def summary(cold, named_stats):
    hot = [0, 0]
    for l in range(LAYERS):
        for e in range(EXPERTS):
            if (l, e) not in cold:
                hot[device(l, e)] += 1
    per_layer = [sum(1 for l2, _ in cold if l2 == l) for l in range(LAYERS)]
    s = {"cold": len(cold), "hot_dev0": hot[0], "hot_dev1": hot[1],
         "cold_per_layer_min": min(per_layer), "cold_per_layer_max": max(per_layer), "inputs": {}}
    for name, stats in named_stats:
        s["inputs"][name] = {"decode_cold_share": round(share(stats, cold, "decode"), 5),
                             "prompt_cold_share": round(share(stats, cold, "prompt"), 5)}
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("args", nargs="+", metavar="stats[:weight] ... cold",
                    help="one or more WW_EXPERT_STATS files (optionally :weight), then the cold count "
                         "(no cold count with --base)")
    ap.add_argument("--decode-weight", type=float, default=50.0,
                    help="one decode routing counts this many prompt routings (default 50)")
    ap.add_argument("--base", metavar="plan.json",
                    help="keep this plan's cold lists verbatim and only add the draft list")
    ap.add_argument("--draft-budget-mib", type=float, default=DRAFT_BUDGET_DEFAULT_MIB,
                    help=f"pinned host RAM for the draft list (default {DRAFT_BUDGET_DEFAULT_MIB} = no draft list; "
                         f"{DRAFT_BUDGET_MIB} MiB = {draft_experts_for_budget(DRAFT_BUDGET_MIB)} drafter experts, "
                         "the lever's size, until a GPU bracket promotes it)")
    ap.add_argument("--out", default="plans/cold-local.json")
    ap.add_argument("--json", action="store_true", help="print the summary as JSON")
    ap.add_argument("--report", action="append", default=[], metavar="stats",
                    help="extra stats file to report cold shares for (not used for the plan)")
    a = ap.parse_args(argv)
    try:
        draft_n = draft_experts_for_budget(a.draft_budget_mib)
    except ValueError as e:
        ap.error(str(e))
    if a.base:
        stats_args = a.args
    else:
        if len(a.args) < 2:
            ap.error("need at least one stats file and the cold count")
        try:
            cold_n = int(a.args[-1])
        except ValueError:
            ap.error(f"the last argument must be the cold expert count, got {a.args[-1]!r}")
        stats_args = a.args[:-1]
    parsed = [parse_input(t) for t in stats_args]
    inputs = [(load_stats(p), w) for p, w in parsed]
    named = [(p, s) for (p, _), (s, _) in zip(parsed, inputs)] + [(p, load_stats(p)) for p in a.report]
    weights = ", ".join(f"{p} x{w:g}" for p, w in parsed)
    norm = "each file normalised to its total, " if len(parsed) > 1 else ""
    draft = draft_list(inputs, draft_n)
    draft_source = (f"{weights}: the {draft_n} most-missed drafter experts ({a.draft_budget_mib:g} MiB) "
                    f"by {norm}draft_misses")
    if a.base:
        with open(a.base) as f:
            doc = json.load(f)
        if not isinstance(doc.get("cold"), dict):
            raise ValueError(f"{a.base}: no \"cold\" object")
        if draft is None:
            raise ValueError("--base: no draft list (the stats files hold no draft_misses, or the budget is 0: "
                             f"pass --draft-budget-mib, e.g. {DRAFT_BUDGET_MIB} = 128 experts)")
        cold = {(int(l), e) for l, ids in doc["cold"].items() for e in ids}
        cold_n = len(cold)
        doc.pop("draft", None)
    else:
        cold = cold_set(scores(inputs, a.decode_weight), cold_n)
        doc = {"source": f"{weights}: {cold_n} coldest of {LAYERS * EXPERTS} by {norm}{a.decode_weight:g}*decode+prompt",
               "cold": plan_json(cold)}
    summ = summary(cold, named)
    if not a.base and len(parsed) > 1:
        doc["inputs"] = [{"stats": p, "weight": w} for p, w in parsed]
        doc["summary"] = summ
    dsumm = draft_summary(draft, named)
    if draft is not None:
        doc["draft"] = draft
        doc["draft_source"] = draft_source
        doc["draft_summary"] = dsumm
    with open(a.out, "w") as f:
        json.dump(doc, f)
    if a.json:
        print(json.dumps(summ | {"draft": dsumm}, indent=1))
        return 0
    print(f"{cold_n} cold experts{' (from ' + a.base + ')' if a.base else ''} -> {a.out}; per layer min/max "
          f"{summ['cold_per_layer_min']}/{summ['cold_per_layer_max']}; hot set per device "
          f"{summ['hot_dev0']}/{summ['hot_dev1']}")
    for name, st in named:
        dec_total = sum(sum(r) for r in st["decode"])
        pro_total = sum(sum(r) for r in st["prompt"])
        i = summ["inputs"][name]
        print(f"{name}: decode routings on cold experts: {100 * i['decode_cold_share']:.2f}% of {dec_total:g}; "
              f"prompt routings: {100 * i['prompt_cold_share']:.2f}% of {pro_total:g}")
    if draft is None:
        print("draft list: none (" + ("budget 0" if draft_n <= 0 else "no draft_misses in the stats") + ")")
    else:
        print(f"draft list: {dsumm['experts']} drafter experts, {dsumm['bytes'] / 1e9:.2f} GB pinned host RAM")
        for name, i in dsumm["inputs"].items():
            print(f"{name}: drafter misses covered: {100 * i['covered_share']:.2f}% of {i['draft_misses']:g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
