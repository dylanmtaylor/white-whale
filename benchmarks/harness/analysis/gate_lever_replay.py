#!/usr/bin/env python3
"""Estimate the gate levers (src/gate_levers.rs) on a WW_CONFIDENCE_TRACE=1 server log (CPU only).

Lever A, WW_GATE_MIN_CHAIN=N: a solo round the gate policy empties verifies the chain's first N drafts.
Lever B, WW_DRAFT_SKIP=1 (k = --skip-after, m = --probe-every): after k consecutive solo learned rounds that accepted
nothing, solo steps skip the learned drafter (target-only, saving its cost), every m-th one probes; an accepted
learned round or lookup round ends the skip. The engine's state machine is mirrored here (SkipState, tests compare).

Input: the same trace boot `confidence_replay.py` reads (`draft-confidence` lines, attributed format). What each
lever needs from a round the policy empties (solo, keep 0):
  - exact: the trace verified >= N drafts there (`kept >= N`), i.e. a threshold-0 trace boot
    (benchmarks/harness/confidence_trace_boot.sh). Accepted = min(traced accepted, N), the same prefix argument as
    confidence_replay.py: greedy verification of a prefix of the traced chain accepts the same prefix.
  - probe: the trace gated the round itself (`kept` < N) but carries `probe_rank` (WW_CONFIDENCE_TRACE=1 together
    with WW_SPEC_PROBE=1 on this branch): the first forced draft is accepted iff probe_rank == 0 (exact); a second one
    (N = 2) is estimated with the fixture's measured first-position rate p (independence, as the tree note §3).
  - unknown: neither: counted as rejected (lower bound) and reported.
  The N = 2 estimate assumes the second draft is accepted independently at p. Chain acceptances correlate (a right
  first token makes the next one likelier), so this is most likely an under-estimate.
Lever B needs only kept/accepted per round in session order (all trace formats with session/round fields).

Holding the traced round sequence fixed is exact for rounds whose committed length does not change. A forced chain
that accepts commits more (the next traced round then starts later than it would) and a skipped round that would
have accepted commits fewer: both are reported (`forced_accepted`, `lost`) and treated as in confidence_replay.py (each traced
round is a sample of a lever round).

Cost: step_ms = S_ref + row_ms * (rows/step - ref rows/step) - draft_ms * skipped steps/step. S_ref is required:
--step-ms (every fixture; pass the MEASURED step of the app C1 regime, ~15 ms at ~50k context, e.g. from the
baseline session's step timing) or --cost NAME=STEP_MS:ROW_MS per fixture (wins). row_ms defaults to --row-ms (1.0).
draft_ms = the learned drafter's cost per solo step (acceptance study §1.4: ~1.9 ms kernels + 0.6 ms host at C1;
default 2.5). Reference = the same policy, levers off. confidence_replay's 23 ms default is the 404k C1 step and is
deliberately not used.

  gate_lever_replay.py LOG --step-ms MS [--phases META] [--policy P] [--config N:S ...] [--json]
  gate_lever_replay.py --self-test
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import confidence_replay as cr  # noqa: E402  # type: ignore[import-not-found]

DRAFT_MS = 2.5


# ---------------------------------------------------------------- the engine's skip state (src/gate_levers.rs)

@dataclass
class SkipState:
    after: int = 4
    probe_every: int = 8
    empty_run: int = 0
    skipping: bool = False
    since_probe: int = 0

    def decide(self, solo: bool) -> str:
        """'draft' | 'skip' | 'probe', for a step that would run the learned drafter."""
        if not solo or not self.skipping:
            return "draft"
        self.since_probe += 1
        if self.since_probe >= self.probe_every:
            self.since_probe = 0
            return "probe"
        return "skip"

    def observe(self, kind: str, accepted: int, solo: bool) -> bool:
        """kind: learned | lookup | target. Returns True when the round ended a skip."""
        if kind in ("learned", "lookup") and accepted > 0:
            was = self.skipping
            self.empty_run, self.skipping, self.since_probe = 0, False, 0
            return was
        if kind == "learned" and solo and not self.skipping:
            self.empty_run += 1
            if self.empty_run >= self.after:
                self.skipping, self.since_probe = True, 0
        return False


# ---------------------------------------------------------------- replay

@dataclass
class Result:
    fixture: str
    config: str
    steps: int = 0
    tokens: float = 0.0
    rows: int = 0
    skipped: int = 0
    probes: int = 0
    recoveries: int = 0
    forced_rounds: int = 0
    forced_verified: int = 0
    forced_accepted: float = 0.0
    forced_exact: int = 0
    forced_probe: int = 0
    forced_unknown: int = 0
    lost: int = 0
    gated_solo_rounds: int = 0
    solo_steps: int = 0
    traced_levers: int = 0
    step_rows: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "step_rows"}
        d["tokens_per_step"] = self.tokens / self.steps if self.steps else 0.0
        d["rows_per_step"] = self.rows / self.steps if self.steps else 0.0
        d["skipped_share"] = self.skipped / self.steps if self.steps else 0.0
        return d


def first_rate(rounds: list[cr.Round], policy: cr.Policy) -> float | None:
    """Measured p: the drafter's first position is right on solo rounds the policy empties."""
    hit = n = 0
    for r in rounds:
        if r.source != "learned" or not r.scores or not r.is_solo() or policy.keep(r.scores, True) != 0:
            continue
        if r.kept >= 1:
            n += 1
            hit += r.accepted >= 1
        elif r.probe_rank is not None:
            n += 1
            hit += r.probe_rank == 0
    return hit / n if n else None


def replay(rounds: list[cr.Round], policy: cr.Policy, fixture: str, min_chain: int = 0, skip: bool = False,
           after: int = 4, probe_every: int = 8) -> Result:
    res = Result(fixture, f"min_chain={min_chain} skip={int(skip)}")
    p = first_rate(rounds, policy)
    states: dict = {}
    steps: dict = {}
    for r in rounds:
        solo = r.is_solo()
        key = cr.step_key(r)
        steps.setdefault(key, [0, solo])
        res.traced_levers += bool(r.min_chain or r.draft_skip)
        st = states.setdefault((r.phase, r.session), SkipState(after, probe_every))
        if r.source != "learned" or not r.scores:
            acc, rows = r.accepted, r.kept + 1
            if skip:
                if st.observe(r.source, acc, solo):
                    res.recoveries += 1
        else:
            decision = st.decide(solo) if skip else "draft"
            keep = policy.keep(r.scores, solo)
            if decision == "skip":
                res.skipped += 1
                res.lost += min(r.accepted, keep)
                acc, rows = 0, 1
            else:
                res.probes += decision == "probe"
                if keep == 0 and solo:
                    res.gated_solo_rounds += 1
                if keep == 0 and solo and min_chain > 0:
                    n = min(min_chain, len(r.scores))
                    res.forced_rounds += 1
                    res.forced_verified += n
                    if r.kept >= n:
                        res.forced_exact += 1
                        acc = min(r.accepted, n)
                    elif r.probe_rank is not None:
                        res.forced_probe += 1
                        acc = 0.0
                        if r.probe_rank == 0:
                            acc = 1.0 + (p or 0.0) * (n - 1) if n > 1 else 1.0
                    else:
                        res.forced_unknown += 1
                        acc = 0
                    res.forced_accepted += acc
                    rows = n + 1
                else:
                    acc, rows = min(r.accepted, keep), keep + 1
                if skip and st.observe("learned", round(acc), solo):
                    res.recoveries += 1
        res.tokens += acc + 1
        res.rows += rows
        steps[key][0] += rows
    res.steps = len(steps)
    res.solo_steps = sum(1 for v in steps.values() if v[1])
    return res


def predict(rep: Result, ref: Result, cost: cr.Cost, draft_ms: float) -> dict:
    step = (cost.step_ms + cost.row_ms * (rep.rows / rep.steps - ref.rows / ref.steps)
            - draft_ms * rep.skipped / rep.steps) if rep.steps else 0.0
    tok_s = 1000.0 * rep.tokens / rep.steps / step if step > 0 else 0.0
    ref_tok_s = 1000.0 * ref.tokens / ref.steps / cost.step_ms if ref.steps and cost.step_ms > 0 else 0.0
    return {"step_ms": step, "tok_s": tok_s, "ref_tok_s": ref_tok_s,
            "delta_pct": 100.0 * (tok_s / ref_tok_s - 1.0) if ref_tok_s else 0.0}


CONFIGS = [(1, False), (2, False), (0, True), (1, True)]


def evaluate(fixtures: dict, policy: cr.Policy, configs, costs: dict, draft_ms: float, after: int,
             probe_every: int, default: cr.Cost | None = None) -> dict:
    out = {}
    for name, rs in fixtures.items():
        ref = replay(rs, policy, name)
        cost = costs.get(name, default)
        if cost is None:
            raise SystemExit(f"no step cost for fixture {name!r}: pass --step-ms (the measured app C1 step) "
                             f"or --cost {name}=STEP_MS:ROW_MS")
        row = {"reference": ref.as_dict(), "p_first": first_rate(rs, policy), "cost": cost.__dict__}
        for n, sk in configs:
            rep = replay(rs, policy, name, n, sk, after, probe_every)
            row[rep.config] = rep.as_dict() | {"prediction": predict(rep, ref, cost, draft_ms)}
        out[name] = row
    return out


def print_report(rep: dict):
    for name, row in rep["fixtures"].items():
        ref = row["reference"]
        p = row["p_first"]
        print(f"\n{name}: steps {ref['steps']} (solo {ref['solo_steps']}), gated solo rounds {ref['gated_solo_rounds']}, "
              f"p(first draft right | gated) = {'-' if p is None else f'{p:.3f}'}, cost {row['cost']}")
        if ref["traced_levers"]:
            print(f"  warning: {ref['traced_levers']} rounds were traced with a lever on; replay a lever-free trace")
        print(f"  {'config':<20} {'tok/step':>8} {'rows/step':>9} {'skip%':>6} {'forced':>6} {'acc/forced':>10} "
              f"{'exact/probe/unk':>16} {'lost':>5} {'recov':>5} {'step ms':>8} {'vs ref':>7}")
        for k, v in row.items():
            if not k.startswith("min_chain"):
                continue
            f = v["forced_rounds"]
            pr = v["prediction"]
            print(f"  {k:<20} {v['tokens_per_step']:>8.3f} {v['rows_per_step']:>9.3f} {100 * v['skipped_share']:>5.1f}% "
                  f"{f:>6} {v['forced_accepted'] / f if f else 0:>10.3f} "
                  f"{v['forced_exact']:>5}/{v['forced_probe']:>4}/{v['forced_unknown']:>5} {v['lost']:>5} "
                  f"{v['recoveries']:>5} {pr['step_ms']:>8.2f} {pr['delta_pct']:>+6.2f}%")


def self_test() -> int:
    import unittest
    here = Path(__file__).resolve()
    suite = unittest.defaultTestLoader.discover(str(here.parents[3] / "tests"), pattern="test_gate_lever_replay.py")
    return 0 if unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful() else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "gate lever replay").split("\n")[0])
    ap.add_argument("log", nargs="?", type=Path)
    ap.add_argument("--phases", type=Path, help="arm .meta with phase markers (as confidence_replay.py)")
    ap.add_argument("--keep-other", action="store_true")
    ap.add_argument("--policy", default=cr.PRODUCTION, help=f"gate policy the levers sit on (default {cr.PRODUCTION})")
    ap.add_argument("--config", action="append", default=[], metavar="N:S",
                    help="min chain N (0-2) and skip S (0/1), e.g. 1:0; default 1:0 2:0 0:1 1:1")
    ap.add_argument("--skip-after", type=int, default=4)
    ap.add_argument("--probe-every", type=int, default=8)
    ap.add_argument("--draft-ms", type=float, default=DRAFT_MS)
    ap.add_argument("--step-ms", type=float, help="measured step ms (S_ref) for every fixture; required unless --cost")
    ap.add_argument("--row-ms", type=float, default=1.0, help="ms per extra verify row (default 1.0, C1)")
    ap.add_argument("--cost", action="append", default=[], metavar="NAME=STEP_MS:ROW_MS")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args(argv)
    if a.self_test:
        return self_test()
    if a.log is None:
        ap.error("log required")
    rounds, _ = cr.read_log(a.log)
    rounds = [r for r in rounds if not r.legacy]
    if not rounds:
        print("no attributed draft-confidence lines (session/round fields needed)", file=sys.stderr)
        return 1
    if a.phases:
        cr.assign_phases(rounds, cr.read_phases(a.phases))
        if not a.keep_other:
            rounds = [r for r in rounds if r.phase != "other"]
    costs = {}
    for c in a.cost:
        name, _, v = c.partition("=")
        s, _, r = v.partition(":")
        costs[name] = cr.Cost(float(s), float(r))
    configs = [(int(c.split(":")[0]), c.split(":")[1] == "1") for c in a.config] or CONFIGS
    report = {"policy": a.policy, "draft_ms": a.draft_ms, "skip_after": a.skip_after, "probe_every": a.probe_every,
              "fixtures": evaluate(cr.by_fixture(rounds), cr.Policy.parse(a.policy), configs, costs, a.draft_ms,
                                   a.skip_after, a.probe_every,
                                   cr.Cost(a.step_ms, a.row_ms) if a.step_ms is not None else None)}
    if a.json:
        print(json.dumps(report, indent=1, default=str))
    else:
        print_report(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
