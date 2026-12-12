#!/usr/bin/env python3
"""Build a decode expert-balance plan (WW_BALANCE_PLAN) from WW_EXPERT_STATS counts.

usage: make_balance_plan.py <expert-stats.json> --cold <cold plan> [--gib-per-device G] [--per-layer N]
                            [--out plans/balance.json]
       make_balance_plan.py --synthetic N --cold <cold plan> [--out ...]

A replica keeps a hot expert on both GPUs so WW_EXPERT_BALANCE can place it on the lighter GPU per decode pass
(docs/notes/expert-balance-2026-12-12.md). The hot set is split by expert parity: layers 0-19 keep even experts on
device 0 and odd ones on device 1, layers 20-39 the reverse, so a replica of (layer, expert) costs one slot
(--slot-mib, 12.68 MiB) on the device the parity rule does not give it.

Stats mode ranks every hot (layer, expert) by its decode routing count and takes the most-routed ones while their
replica device has budget left (--gib-per-device each) and the layer has fewer than --per-layer replicas. Cold-plan
experts are never chosen (they are not pinned). It prints the decode routing share the replicas cover: the routes a
balanced pass may move. The note's trace model (session O, planning C1 T = 1) prices a movable job share f at
-0.11 / -0.20 / -0.34 / -0.42 ms per traced step for f = 0.05 / 0.10 / 0.20 / 0.30; the kill rule of the plan is a
covered share under 0.10 at the budget production can spare.

Synthetic mode (for the GPU identity test, no stats needed): the N lowest-numbered hot experts of each layer.
"""
import argparse
import json
import sys

LAYERS, EXPERTS = 40, 384


def replica_device(layer: int, expert: int) -> int:
    """The device a replica of (layer, expert) occupies: the one the parity rule (WW_OWNER_DIV=2) does not give it."""
    owner = 0 if layer < 20 else 1
    return 1 - owner if expert % 2 == 0 else owner


def cold_set(plan: dict) -> set:
    return {(int(l), e) for l, ids in plan.get("cold", {}).items() for e in ids}


def from_stats(stats: dict, cold: set, gib_per_device: float, per_layer: int, slot_mib: float) -> tuple:
    if stats.get("layers") != LAYERS or stats.get("experts") != EXPERTS:
        raise ValueError(f"stats shape {stats.get('layers')} x {stats.get('experts')}, want {LAYERS} x {EXPERTS}")
    decode = stats["decode"]
    budget = [int(gib_per_device * 1024 / slot_mib)] * 2
    ranked = sorted(((decode[l][e], l, e) for l in range(LAYERS) for e in range(EXPERTS)
                     if (l, e) not in cold and decode[l][e] > 0), key=lambda x: (-x[0], x[1], x[2]))
    chosen, per = {}, [0] * LAYERS
    for count, l, e in ranked:
        d = replica_device(l, e)
        if budget[d] == 0 or per[l] >= per_layer:
            continue
        budget[d] -= 1
        per[l] += 1
        chosen.setdefault(l, []).append(e)
    total = sum(sum(row) for row in decode)
    covered = sum(decode[l][e] for l, ids in chosen.items() for e in ids)
    devices = [sum(1 for l, ids in chosen.items() for e in ids if replica_device(l, e) == d) for d in (0, 1)]
    summary = {"replicas": sum(per), "replicas_dev0": devices[0], "replicas_dev1": devices[1],
               "gib_dev0": round(devices[0] * slot_mib / 1024, 2), "gib_dev1": round(devices[1] * slot_mib / 1024, 2),
               "decode_routes": total, "covered_routes": covered,
               "covered_share": round(covered / total, 4) if total else 0.0}
    return chosen, summary


def synthetic(cold: set, n: int) -> tuple:
    chosen = {}
    for l in range(LAYERS):
        ids = [e for e in range(EXPERTS) if (l, e) not in cold][:n]
        if ids:
            chosen[l] = ids
    count = sum(len(v) for v in chosen.values())
    return chosen, {"replicas": count, "synthetic": n}


def plan_json(chosen: dict, source: str, summary: dict) -> dict:
    return {"source": source, "summary": summary,
            "replicate": {str(l): sorted(ids) for l, ids in sorted(chosen.items())}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stats", nargs="?", help="WW_EXPERT_STATS file")
    ap.add_argument("--cold", required=True, help="the cold plan the engine boots with (WW_COLD_PLAN)")
    ap.add_argument("--gib-per-device", type=float, default=1.0)
    ap.add_argument("--per-layer", type=int, default=16, help="replicas per layer at most")
    ap.add_argument("--slot-mib", type=float, default=12.68, help="one full expert slot")
    ap.add_argument("--synthetic", type=int, help="N lowest-numbered hot experts per layer (identity test)")
    ap.add_argument("--out", default="plans/balance.json")
    a = ap.parse_args(argv)
    cold = cold_set(json.load(open(a.cold)))
    if a.synthetic is not None:
        if a.synthetic <= 0:
            ap.error("--synthetic needs N > 0")
        chosen, summary = synthetic(cold, a.synthetic)
        source = f"synthetic: {a.synthetic} lowest-numbered hot experts per layer (cold plan {a.cold})"
    elif a.stats:
        chosen, summary = from_stats(json.load(open(a.stats)), cold, a.gib_per_device, a.per_layer, a.slot_mib)
        source = (f"{a.stats}: most-routed hot experts, {a.gib_per_device} GiB per device, at most {a.per_layer} "
                  f"per layer (cold plan {a.cold})")
    else:
        ap.error("give a stats file or --synthetic N")
    if not chosen:
        print("no expert qualifies (empty stats or budget)", file=sys.stderr)
        return 1
    json.dump(plan_json(chosen, source, summary), open(a.out, "w"))
    print(f"{summary['replicas']} replicas -> {a.out}: " + ", ".join(f"{k} {v}" for k, v in summary.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
