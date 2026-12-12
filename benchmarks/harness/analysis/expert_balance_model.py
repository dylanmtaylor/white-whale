#!/usr/bin/env python3
"""usage: expert_balance_model.py <passes.json>   (nsys_expert_balance.py --json output)

Prices the decode expert-balance options of docs/notes/expert-balance-2026-12-12.md on the traced passes. Standard
library only.

MODEL
  chain(j)  median traced expert-chain ms of a device running j jobs (from the same passes; beyond the largest
            observed count, +9.5 us per job).
  span      per pass, max(chain(j_owner), start_lag + chain(j_peer)): the MoE critical span as the model sees it
            (start_lag = the peer chain's traced start minus the owner's).
  options   every option moves jobs between the two chains of a pass and is priced as the change of the summed span,
            in traced ms per step:
            free split      any split of the pass's jobs (every expert on both devices; the ideal);
            static shift    the best constant job shift per layer (an ideal static re-partition, fitted in sample:
                            an upper bound for any load-based plan);
            owner swap      per layer, the parity rule or its mirror, whichever is better (in sample);
            replicas f      each job movable with probability f (a replica set covering a job share f), placed by
                            the engine's rule (lighter chain first).
"""
import collections
import json
import random
import statistics
import sys

if len(sys.argv) != 2:
    sys.exit(__doc__)
d = json.load(open(sys.argv[1]))
P, steps = d["passes"], d["steps"]
by = collections.defaultdict(list)
for r in P:
    by[r["jobs_o"]].append(r["ms_o"] * 1e3)
    by[r["jobs_p"]].append(r["ms_p"] * 1e3)
tab = {j: statistics.median(v) for j, v in by.items() if len(v) >= 5}
top = max(tab)


def chain(j):
    if j <= 0:
        return 0.0
    if j in tab:
        return tab[j]
    if j > top:
        return tab[top] + 9.5 * (j - top)
    lo = max(k for k in tab if k < j)
    hi = min(k for k in tab if k > j)
    return tab[lo] + (tab[hi] - tab[lo]) * (j - lo) / (hi - lo)


def span(jo, jp, lag):
    return max(chain(jo), lag + chain(jp))


def best(total, lag, lo, hi):
    return min(span(jo, total - jo, lag) for jo in range(lo, hi + 1))


lag = lambda r: r["start_lag"] * 1e3
per_step = lambda us: us / steps / 1e3
today = sum(span(r["jobs_o"], r["jobs_p"], lag(r)) for r in P)
print(f"{sys.argv[1]}: {steps} steps, {len(P)} passes; modelled MoE span today {per_step(today):.3f} ms per step")
free = sum(best(r["jobs_o"] + r["jobs_p"], lag(r), 0, r["jobs_o"] + r["jobs_p"]) for r in P)
print(f"free split (every expert on both devices): {per_step(free - today):+.3f} ms per step")
layers = collections.defaultdict(list)
for r in P:
    layers[r["layer"]].append(r)
static = swap = 0.0
for rs in layers.values():
    shifted = []
    for shift in range(-8, 9):
        v = 0.0
        for r in rs:
            total = r["jobs_o"] + r["jobs_p"]
            jo = min(max(r["jobs_o"] + shift, 0), total)
            v += span(jo, total - jo, lag(r))
        shifted.append(v)
    static += min(shifted)
    swap += min(sum(span(r["jobs_o"], r["jobs_p"], lag(r)) for r in rs),
                sum(span(r["jobs_p"], r["jobs_o"], lag(r)) for r in rs))
print(f"static shift per layer (in-sample upper bound): {per_step(static - today):+.3f} ms per step")
print(f"owner swap per layer (in sample): {per_step(swap - today):+.3f} ms per step")
random.seed(1)
for f in (0.05, 0.10, 0.20, 0.30, 0.50):
    v = 0.0
    for r in P:
        mo = sum(random.random() < f for _ in range(r["jobs_o"]))
        mp = sum(random.random() < f for _ in range(r["jobs_p"]))
        v += best(r["jobs_o"] + r["jobs_p"], lag(r), r["jobs_o"] - mo, r["jobs_o"] + mp)
    print(f"replicas, movable job share {f:.2f}: {per_step(v - today):+.3f} ms per step")
