#!/usr/bin/env python3
"""Replay decode routing through a model of the expert cache and predict misses per step.

usage: expert_cache_sim.py --plan NAME=cold.json [--plan ...] --phase stats.json:STEPS [--phase ...]
                           [--rows R] [--cache-gib G] [--extra-gib X] [--draft-slots N] [--seed S] [--json]

What it models (src/moe.rs, `DeviceCache`):
- Two GPUs. A hot expert (not in the cold plan) is pinned on its parity device (`WW_HOT_PIN=1`,
  make_plan.device). Each device has `cache-gib` / 12.70 MiB full slots (`WW_MOE_CACHE_GIB`;
  80 GiB = 6,451 slots); `--draft-slots` of device 1's are held by the drafter's experts (not
  pinned in production, but touched every step); the rest is the LFU region for cold experts.
  `--extra-gib` adds slots per device (the adaptive cap, `WW_MOE_CACHE_ADAPTIVE`).
- The LFU: one count per (layer, expert) for the process lifetime (an evicted expert keeps it),
  one touch per distinct expert per layer pass, eviction of the lowest (count, last stamp) among
  slots not touched in the current pass (`eviction_candidate`, `age <= group_start`).
- Routing: no per-step routing traces are recorded (WW_EXPERT_STATS keeps counts only), so each
  step draws `rows` decode rows per layer, each picking 6 distinct experts in proportion to the
  phase's decode counts for that layer (independent rows: an upper bound on distinct experts
  per pass; `--rows` is the effective row count, calibrate it against /metrics `jobs/pass`).
- Phases run in order on one cache (e.g. coding warm-up, then planning); the report covers the
  last phase. Prompts are not modelled (cold experts reach prompts through the pinned ring).

Output per plan: misses per step (all and the last phase's second half), layer passes with at
least one miss per step (`decode_moe.fetch_split_layers`), distinct experts per pass. The kill
rule of lever g1 compares two plans' misses per step (< 40 % fewer = kill).
"""
import argparse
import bisect
import heapq
import json
import random
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import make_plan  # noqa: E402

LAYERS, EXPERTS, TOP_K = make_plan.LAYERS, make_plan.EXPERTS, 6
SLOT_BYTES = 3 * (5120 * 2304 * 3 // 8 + 2 * (5120 + 2304))  # src/moe.rs SLOT_BYTES


def slots_for_gib(gib):
    return max(1, int(gib * (1 << 30)) // SLOT_BYTES)


class Router:
    """Draws decode rows from one stats file's per-layer decode counts."""

    def __init__(self, stats, rng):
        self.rng = rng
        self.cum = []
        for l in range(LAYERS):
            acc, c = 0, []
            for e in range(EXPERTS):
                acc += stats["decode"][l][e]
                c.append(acc)
            if acc <= 0:
                raise ValueError(f"layer {l}: no decode routings in the stats")
            self.cum.append(c)

    def row(self, layer):
        c = self.cum[layer]
        total = c[-1]
        picked = set()
        guard = 0
        while len(picked) < TOP_K:
            picked.add(bisect.bisect_right(c, self.rng.random() * total))
            guard += 1
            if guard > 10000:  # fewer than 6 experts with mass: fill with the lowest ids
                for e in range(EXPERTS):
                    if len(picked) == TOP_K:
                        break
                    picked.add(e)
        return picked


class Device:
    def __init__(self, lfu_slots):
        self.cap = lfu_slots
        self.resident = {}  # key -> (count, stamp) as in the heap
        self.heap = []

    def push(self, key, count, stamp):
        self.resident[key] = (count, stamp)
        heapq.heappush(self.heap, (count, stamp, key))
        if len(self.heap) > 4 * self.cap + 64:  # drop stale entries
            self.heap = [(c, s, k) for k, (c, s) in self.resident.items()]
            heapq.heapify(self.heap)

    def evict(self, group_start):
        """Lowest (count, stamp) among slots not touched in this pass; skipped entries go back."""
        kept = []
        victim = None
        while self.heap:
            entry = heapq.heappop(self.heap)
            count, stamp, key = entry
            if self.resident.get(key) != (count, stamp):
                continue  # stale
            if stamp > group_start:
                kept.append(entry)
                continue
            victim = key
            break
        for entry in kept:
            heapq.heappush(self.heap, entry)
        if victim is None:
            return False
        del self.resident[victim]
        return True


class Cache:
    def __init__(self, cold, slots_per_device, draft_slots):
        self.cold = cold
        hot = [0, 0]
        for l in range(LAYERS):
            for e in range(EXPERTS):
                if (l, e) not in cold:
                    hot[make_plan.device(l, e)] += 1
        lfu = [slots_per_device - hot[0], slots_per_device - hot[1] - draft_slots]
        if min(lfu) < 1:
            raise ValueError(f"the hot set ({hot}) and drafter slots do not fit {slots_per_device} slots per device")
        self.lfu_slots = lfu
        self.devices = [Device(n) for n in lfu]
        self.count = {}
        self.clock = 0

    def layer_pass(self, layer, experts):
        """One decode layer pass over its distinct experts (ascending, like `acquire_routed`).
        Returns the misses."""
        misses = 0
        group_start = self.clock
        for e in sorted(experts):
            key = (layer, e)
            if key not in self.cold:
                continue  # pinned hot expert
            dev = self.devices[make_plan.device(layer, e)]
            self.clock += 1
            n = self.count.get(key, 0) + 1
            self.count[key] = n
            if key not in dev.resident:
                misses += 1
                if len(dev.resident) >= dev.cap and not dev.evict(group_start):
                    continue  # every slot is in use by this pass: the engine would fail; not reached at 1,000+ slots
            dev.push(key, n, self.clock)
        return misses


def run(cold, phases, rows, slots_per_device, draft_slots, seed):
    """phases: [(stats, steps)]. Returns the counters of the last phase."""
    rng = random.Random(seed)
    cache = Cache(cold, slots_per_device, draft_slots)
    lo, frac = int(rows), rows - int(rows)
    out = None
    for i, (stats, steps) in enumerate(phases):
        router = Router(stats, rng)
        last = i == len(phases) - 1
        c = {"steps": 0, "misses": 0, "miss_layers": 0, "distinct": 0, "passes": 0,
             "late_steps": 0, "late_misses": 0}
        for s in range(steps):
            r = lo + (1 if rng.random() < frac else 0)
            step_misses = 0
            for layer in range(LAYERS):
                experts = set()
                for _ in range(r):
                    experts |= router.row(layer)
                m = cache.layer_pass(layer, experts)
                step_misses += m
                if last:
                    c["distinct"] += len(experts)
                    c["passes"] += 1
                    c["miss_layers"] += m > 0
            if last:
                c["steps"] += 1
                c["misses"] += step_misses
                if s >= steps // 2:
                    c["late_steps"] += 1
                    c["late_misses"] += step_misses
        out = c
    return {
        "lfu_slots": cache.lfu_slots,
        "misses_per_step": out["misses"] / max(out["steps"], 1),
        "misses_per_step_second_half": out["late_misses"] / max(out["late_steps"], 1),
        "miss_layers_per_step": out["miss_layers"] / max(out["steps"], 1),
        "distinct_per_pass": out["distinct"] / max(out["passes"], 1),
    }


def parse_phase(text):
    path, sep, steps = text.rpartition(":")
    if not sep or not path:
        raise ValueError(f"{text}: expected stats.json:STEPS")
    return path, int(steps)


def load_plan(path):
    with open(path) as f:
        return {(int(l), e) for l, ids in json.load(f)["cold"].items() for e in ids}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--plan", action="append", required=True, metavar="NAME=cold.json")
    ap.add_argument("--phase", action="append", required=True, metavar="stats.json:STEPS")
    ap.add_argument("--rows", type=float, default=3.0,
                    help="effective decode rows per layer pass (calibrate: distinct_per_pass against "
                         "/metrics expert_jobs per resident layer pass)")
    ap.add_argument("--cache-gib", type=float, default=80.0, help="WW_MOE_CACHE_GIB")
    ap.add_argument("--extra-gib", type=float, default=0.0, help="adaptive cap: extra GiB per device")
    ap.add_argument("--draft-slots", type=int, default=384, help="device-1 slots the drafter's experts hold")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    phases = [(make_plan.load_stats(p), n) for p, n in map(parse_phase, a.phase)]
    slots = slots_for_gib(a.cache_gib) + (slots_for_gib(a.extra_gib) if a.extra_gib > 0 else 0)
    results = {}
    for spec in a.plan:
        name, _, path = spec.partition("=")
        if not path:
            name, path = path or spec, spec
        results[name] = run(load_plan(path), phases, a.rows, slots, a.draft_slots, a.seed)
    names = list(results)
    if len(names) >= 2:
        base = results[names[0]]["misses_per_step_second_half"]
        for n in names[1:]:
            r = results[n]["misses_per_step_second_half"]
            results[n]["reduction_vs_" + names[0]] = (1 - r / base) if base else 0.0
    if a.json:
        print(json.dumps(results, indent=1))
        return 0
    print(f"slots per device {slots}, rows {a.rows}, phases " + ", ".join(a.phase))
    for n, r in results.items():
        red = next((f", {100 * v:.1f} % fewer misses than {k[13:]}" for k, v in r.items()
                    if k.startswith("reduction_vs_")), "")
        print(f"{n}: LFU slots {r['lfu_slots']}, misses/step {r['misses_per_step']:.2f} "
              f"(second half {r['misses_per_step_second_half']:.2f}), miss layers/step "
              f"{r['miss_layers_per_step']:.2f}, distinct/pass {r['distinct_per_pass']:.2f}{red}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
