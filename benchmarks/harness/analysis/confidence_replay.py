#!/usr/bin/env python3
"""Replay draft-confidence gate policies on a WW_CONFIDENCE_TRACE=1 server log (CPU only).

Input: the server log of a trace boot (`docker logs -t`, plain or .gz) holding one `draft-confidence` line per verified
decode round. Ideally the boot ran `WW_CONFIDENCE_THRESHOLD=0`, so every learned round shows its full-width proposal,
its full confidence curve and its true accepted length (benchmarks/harness/confidence_trace_boot.sh).

Line format (docs/engine.md, `WW_CONFIDENCE_TRACE`; since 2026-12-07):
  draft-confidence kept=K accepted=A scores=[s1, ..., sW] session=S step=N round=R source=learned|lookup|target
                   width=W sessions=V solo=0|1 pos=P prompt=L committed=[t0, ..., tA]
With WW_CONFIDENCE_POLICY[_SOLO] set the engine appends ` policy=SOLO/MULTI` (the policy it gated with, in this
tool's notation); `kept` then equals `Policy.parse(policy).keep(scores, sessions == 1)` on every learned round, which
the report checks (`policy check`). The legacy line (`kept accepted scores` only, learned rounds only) is also read: each line is then its own step of an
unknown session (`--legacy-sessions` says whether to treat it as solo or multi).

Exactness. The gate truncates a proposal after the Markov chain has drafted it (`Gate::evaluate` / `finish_host`:
`proposed.truncate(keep)`, `src/draft/confidence.rs`). At the same width a policy's proposal is therefore a prefix
(length k) of the traced one, and greedy verification walks it front to back (`verify_proposals`), the target's token at
row i depending only on the committed prefix plus proposals 0..i-1. So in that round the policy accepts min(a, k) and
commits min(a, k) + 1 tokens, with k + 1 verify rows: exact. Rows of *other* sessions in the step drive expert reads and
step time but not acceptance (greedy outputs are batch-invariant: identical hashes across K7/K9/gate arms).
The exception is the round *boundary*: when k < a the policy commits fewer tokens, so its next round starts at a
position the trace never drafted from. The replay holds the traced round sequence fixed (each traced round is a sample
of a policy round; tokens per step and rows per step are averaged over them), which is exact for any policy that never
cuts below the accepted length and an approximation otherwise (conservative: the cut tokens were drafter-predictable).
In multi-session runs the same shift moves sessions' finish times, so steps can change between solo (K=9, solo gate)
and multi (K=7) width; rounds are replayed at the width they were drafted at. A cap is a truncation of the K-wide
draft, not a smaller K (the DSpark block is non-causal: a smaller K drafts different tokens). Rounds where the policy
keeps more than the trace proposed and every traced proposal was accepted are counted as `inexact` (lower bound).

Cost model (docs/notes/speculation-acceptance-study-2026-12-07.md section 1.4): step_ms = S_ref + row_ms * (rows - R_ref),
where S_ref is the measured production step of the fixture, R_ref its verify rows per step under the reference policy
replayed on the same trace (default `fixed:0.4/fixed:0.5`, production) and row_ms ~1.0 ms at C1, 0.8-1.0 at C6.
Drafting cost is unchanged by any replayable policy (the drafter always runs at the traced width).

Policies: SOLO[/MULTI], each `none` or components joined by '+': fixed:T, depth:T1,T2,... (last repeats),
ramp:T0,D (T0 + D * depth), survival:C (stop when the product of scores < C), cap:L. Solo = one verifying session.

  confidence_replay.py LOG --phases META [--policy P ...] [--sweep] [--histogram] [--per-session] [--json]
  confidence_replay.py --self-test
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

PRODUCTION = "fixed:0.4/fixed:0.5"
# Fixture name -> (S_ref step ms, ms per verify row). Study section 1.1 / 1.4 (r71 production).
DEFAULT_COSTS = {"c1": (23.03, 1.0), "c6": (62.7, 0.9), "25k": (59.7, 0.9), "essay": (62.7, 0.9)}

_TS = re.compile(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(\.\d+)?(Z|[+-]\d\d:\d\d)?\s+")
_FIELD = re.compile(r"(\w+)=(\[[^\]]*\]|\S+)")
_STEP_TIMING = re.compile(
    r"step-timing steps=(\d+) sessions=([\d.]+) base_rows=([\d.]+) draft_width=([\d.]+) "
    r"draft_ms=([\d.]+) forward_ms=([\d.]+) finish_ms=([\d.]+)")


def parse_ts(text: str) -> datetime | None:
    m = re.match(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(\.\d+)?(Z|[+-]\d\d:?\d\d)?$", text.strip())
    if not m:
        return None
    frac = (m.group(2) or "")[:7]
    tz = m.group(3) or "Z"
    tz = "+00:00" if tz == "Z" else tz
    if len(tz) == 5:
        tz = tz[:3] + ":" + tz[3:]
    dt = datetime.fromisoformat(m.group(1) + frac + tz)
    return dt.astimezone(timezone.utc)


def _list(text: str, kind=float) -> list:
    inner = text.strip()[1:-1].strip()
    return [kind(x) for x in inner.split(",")] if inner else []


@dataclass
class Round:
    kept: int
    accepted: int
    scores: list[float]
    session: int | None = None
    step: int | None = None
    round: int | None = None
    source: str = "learned"
    width: int | None = None
    sessions: int | None = None
    solo: bool | None = None
    pos: int | None = None
    prompt: int | None = None
    committed: list[int] | None = None
    policy: str | None = None
    # src/gate_levers.rs fields (absent = 0 / None): `min_chain=N` on a round the gate emptied and
    # WW_GATE_MIN_CHAIN forced to N drafts (kept = N then), `draft_skip=skip|probe` on a WW_DRAFT_SKIP
    # decision, `probe_rank=R` (WW_SPEC_PROBE) on a gated round: the committed token's rank in the drafter's
    # first-position top-4 (-1 = not among them).
    min_chain: int = 0
    draft_skip: str | None = None
    probe_rank: int | None = None
    ts: datetime | None = None
    lineno: int = 0
    phase: str = "all"

    @property
    def legacy(self) -> bool:
        return self.session is None

    def is_solo(self, legacy_sessions: int = 1) -> bool:
        return (self.sessions if self.sessions is not None else legacy_sessions) <= 1


@dataclass
class StepTiming:
    sessions: float
    base_rows: float
    draft_width: float
    draft_ms: float
    forward_ms: float
    finish_ms: float
    ts: datetime | None
    phase: str = "all"

    @property
    def step_ms(self) -> float:
        return self.draft_ms + self.forward_ms + self.finish_ms


def parse_line(line: str, lineno: int = 0) -> Round | StepTiming | None:
    ts = None
    m = _TS.match(line)
    if m:
        ts = parse_ts(m.group(1) + (m.group(2) or "") + (m.group(3) or "Z"))
    i = line.find("draft-confidence ")
    if i < 0:
        s = _STEP_TIMING.search(line)
        if s:
            v = [float(x) for x in s.groups()]
            return StepTiming(v[1], v[2], v[3], v[4], v[5], v[6], ts)
        return None
    fields = dict(_FIELD.findall(line[i + len("draft-confidence "):]))
    if "kept" not in fields or "accepted" not in fields or "scores" not in fields:
        return None
    r = Round(kept=int(fields["kept"]), accepted=int(fields["accepted"]), scores=_list(fields["scores"]), ts=ts,
              lineno=lineno)
    if "session" in fields:
        r.session = int(fields["session"])
        r.step = int(fields["step"])
        r.round = int(fields["round"])
        r.source = fields["source"]
        r.width = int(fields["width"])
        r.sessions = int(fields["sessions"])
        r.solo = fields["solo"] == "1"
        r.pos = int(fields["pos"])
        r.prompt = int(fields["prompt"])
        r.committed = _list(fields["committed"], int)
    r.policy = fields.get("policy")
    r.min_chain = int(fields.get("min_chain", 0))
    r.draft_skip = fields.get("draft_skip")
    r.probe_rank = int(fields["probe_rank"]) if "probe_rank" in fields else None
    return r


def read_log(path_or_lines) -> tuple[list[Round], list[StepTiming]]:
    if isinstance(path_or_lines, (str, Path)):
        p = Path(path_or_lines)
        opener = gzip.open if p.suffix == ".gz" else open
        with opener(p, "rt", errors="replace") as f:
            lines = f.read().splitlines()
    else:
        lines = list(path_or_lines)
    rounds, timings = [], []
    for n, line in enumerate(lines, 1):
        x = parse_line(line, n)
        if isinstance(x, Round):
            rounds.append(x)
        elif isinstance(x, StepTiming):
            timings.append(x)
    return rounds, timings


def read_phases(path_or_lines) -> list[tuple[str, datetime | None, datetime]]:
    """`phase_start_<name> <iso>` / `phase_<name> <iso>` markers (arm.sh .meta) -> [(name, start, end)].
    Without a start marker a phase starts at the previous phase's end (the first at the `serving` marker)."""
    lines = Path(path_or_lines).read_text().splitlines() if isinstance(path_or_lines, (str, Path)) else path_or_lines
    starts: dict[str, datetime] = {}
    out = []
    prev_end = None
    for line in lines:
        parts = line.split()
        if len(parts) < 2:
            continue
        ts = parse_ts(parts[1])
        if ts is None:
            continue
        if parts[0] == "serving":
            prev_end = ts
        elif parts[0].startswith("phase_start_"):
            starts[parts[0][len("phase_start_"):]] = ts
        elif parts[0].startswith("phase_"):
            name = parts[0][len("phase_"):]
            out.append((name, starts.get(name, prev_end), ts))
            prev_end = ts
    return out


def assign_phases(items, phases, default="other"):
    for x in items:
        x.phase = default
        if x.ts is None:
            continue
        for name, start, end in phases:
            if (start is None or x.ts >= start) and x.ts <= end:
                x.phase = name
                break


# ---------------------------------------------------------------- policies

class Rule:
    def stop(self, scores: list[float]) -> int:
        raise NotImplementedError


class Fixed(Rule):
    def __init__(self, t: float):
        self.t = t

    def stop(self, scores):
        return next((j for j, s in enumerate(scores) if s < self.t), len(scores))


class Depth(Rule):
    def __init__(self, ts: list[float]):
        self.ts = ts

    def stop(self, scores):
        return next((j for j, s in enumerate(scores) if s < self.ts[min(j, len(self.ts) - 1)]), len(scores))


class Ramp(Rule):
    def __init__(self, t0: float, d: float):
        self.t0, self.d = t0, d

    def stop(self, scores):
        return next((j for j, s in enumerate(scores) if s < self.t0 + self.d * j), len(scores))


class Survival(Rule):
    def __init__(self, c: float):
        self.c = c

    def stop(self, scores):
        p = 1.0
        for j, s in enumerate(scores):
            p *= s
            if p < self.c:
                return j
        return len(scores)


class Cap(Rule):
    def __init__(self, n: int):
        self.n = n

    def stop(self, scores):
        return min(self.n, len(scores))


def parse_side(text: str) -> list[Rule]:
    text = text.strip()
    if text in ("", "none"):
        return []
    rules = []
    for comp in text.split("+"):
        kind, _, arg = comp.strip().partition(":")
        if kind == "fixed":
            rules.append(Fixed(float(arg)))
        elif kind == "depth":
            rules.append(Depth([float(x) for x in arg.split(",")]))
        elif kind == "ramp":
            t0, d = arg.split(",")
            rules.append(Ramp(float(t0), float(d)))
        elif kind == "survival":
            rules.append(Survival(float(arg)))
        elif kind == "cap":
            rules.append(Cap(int(arg)))
        else:
            raise ValueError(f"unknown policy component {comp!r}")
    return rules


@dataclass
class Policy:
    name: str
    solo: list[Rule]
    multi: list[Rule]

    @classmethod
    def parse(cls, spec: str) -> "Policy":
        solo, _, multi = spec.partition("/")
        return cls(spec, parse_side(solo), parse_side(multi if multi else solo))

    def keep(self, scores: list[float], solo: bool) -> int:
        rules = self.solo if solo else self.multi
        return min([r.stop(scores) for r in rules], default=len(scores))


def policy_mismatches(rounds: list[Round], legacy_sessions: int = 1) -> tuple[int, int]:
    """Learned rounds traced with `policy=` -> (checked, kept != what the policy keeps on the traced scores).
    The engine evaluates the same rule on the same printed scores (src/confidence_policy.rs), so this is 0."""
    checked = bad = 0
    for r in rounds:
        if r.policy is None or r.source != "learned" or not r.scores:
            continue
        checked += 1
        keep = Policy.parse(r.policy).keep(r.scores, r.is_solo(legacy_sessions))
        if keep == 0 and r.min_chain:
            keep = min(r.min_chain, len(r.scores))  # WW_GATE_MIN_CHAIN forced the emptied round
        bad += keep != r.kept
    return checked, bad


# ---------------------------------------------------------------- replay

@dataclass
class Replay:
    fixture: str
    policy: str
    rounds: dict = field(default_factory=lambda: {"learned": 0, "lookup": 0, "target": 0})
    steps: int = 0
    learned_proposed: int = 0
    learned_accepted: int = 0
    tokens: int = 0
    rows: int = 0
    inexact: int = 0
    cut_below_accepted: int = 0
    sessions_sum: int = 0
    # Learned rounds the trace boot itself gated (kept < width): threshold was not 0, so acceptance past `kept`
    # is unknown and policies keeping more are lower bounds there.
    gated: int = 0

    @property
    def tokens_per_step(self):
        return self.tokens / self.steps if self.steps else 0.0

    @property
    def rows_per_step(self):
        return self.rows / self.steps if self.steps else 0.0

    def as_dict(self):
        n = self.rounds["learned"]
        return {
            "fixture": self.fixture, "policy": self.policy, "steps": self.steps, "rounds": dict(self.rounds),
            "learned_proposed_per_round": self.learned_proposed / n if n else 0.0,
            "learned_accepted_per_round": self.learned_accepted / n if n else 0.0,
            "tokens_per_step": self.tokens_per_step, "rows_per_step": self.rows_per_step,
            "sessions_per_step": self.sessions_sum / self.steps if self.steps else 0.0,
            "inexact_rounds": self.inexact, "cut_below_accepted": self.cut_below_accepted,
            "gated_learned_rounds": self.gated,
        }


def replay_round(r: Round, policy: Policy | None, legacy_sessions: int = 1) -> tuple[int, int, int, bool, bool]:
    """-> (proposed, accepted, rows, inexact, cut). `policy=None` replays the trace as recorded."""
    if r.source != "learned" or policy is None or not r.scores:
        return r.kept, r.accepted, r.kept + 1, False, False
    k = policy.keep(r.scores, r.is_solo(legacy_sessions))
    inexact = k > r.kept and r.accepted == r.kept
    acc = min(r.accepted, k)
    return k, acc, k + 1, inexact, k < r.accepted


def step_key(r: Round):
    return (r.phase, r.step) if r.step is not None else (r.phase, "line", r.lineno)


def replay(rounds: list[Round], policy: Policy | None, fixture: str, legacy_sessions: int = 1) -> Replay:
    out = Replay(fixture, policy.name if policy else "trace")
    steps = {}
    for r in rounds:
        proposed, acc, rows, inexact, cut = replay_round(r, policy, legacy_sessions)
        out.rounds[r.source] = out.rounds.get(r.source, 0) + 1
        if r.source == "learned":
            out.gated += r.kept < len(r.scores)
            out.learned_proposed += proposed
            out.learned_accepted += acc
        out.tokens += acc + 1
        out.rows += rows
        out.inexact += inexact
        out.cut_below_accepted += cut
        steps.setdefault(step_key(r), r.sessions if r.sessions is not None else legacy_sessions)
    out.steps = len(steps)
    out.sessions_sum = sum(steps.values())
    return out


@dataclass
class Cost:
    step_ms: float
    row_ms: float


def cost_for(fixture: str, costs: dict[str, Cost], mean_sessions: float, row_c1: float | None,
             row_c6: float | None) -> Cost:
    if fixture in costs:
        c = costs[fixture]
    else:
        key = next((k for k in DEFAULT_COSTS if k in fixture), None)
        if key is None:
            key = "c1" if mean_sessions <= 1.5 else "c6"
        c = Cost(*DEFAULT_COSTS[key])
    solo = mean_sessions <= 1.5
    if solo and row_c1 is not None:
        c = Cost(c.step_ms, row_c1)
    if not solo and row_c6 is not None:
        c = Cost(c.step_ms, row_c6)
    return c


def predict(rep: Replay, ref: Replay, cost: Cost) -> dict:
    step = cost.step_ms + cost.row_ms * (rep.rows_per_step - ref.rows_per_step)
    tok_s = 1000.0 * rep.tokens_per_step / step if step > 0 else 0.0
    ref_tok_s = 1000.0 * ref.tokens_per_step / cost.step_ms if cost.step_ms > 0 else 0.0
    return {"step_ms": step, "tok_s": tok_s, "ref_tok_s": ref_tok_s,
            "delta_pct": 100.0 * (tok_s / ref_tok_s - 1.0) if ref_tok_s else 0.0,
            "cost": {"step_ms": cost.step_ms, "row_ms": cost.row_ms, "ref_rows_per_step": ref.rows_per_step}}


def by_fixture(rounds: list[Round]) -> dict[str, list[Round]]:
    out: dict[str, list[Round]] = {}
    for r in rounds:
        out.setdefault(r.phase, []).append(r)
    return out


def evaluate(fixtures: dict[str, list[Round]], policy: Policy, reference: Policy | None, costs, row_c1=None,
             row_c6=None, legacy_sessions=1) -> dict[str, dict]:
    res = {}
    for name, rs in fixtures.items():
        ref = replay(rs, reference, name, legacy_sessions)
        rep = replay(rs, policy, name, legacy_sessions)
        mean_sessions = ref.sessions_sum / ref.steps if ref.steps else 1.0
        c = cost_for(name, costs, mean_sessions, row_c1, row_c6)
        res[name] = rep.as_dict() | {"prediction": predict(rep, ref, c)}
    return res


# ---------------------------------------------------------------- histogram

def histogram(rounds: list[Round]) -> dict:
    learned = [r for r in rounds if r.source == "learned" and r.scores]
    if not learned:
        return {"learned_rounds": 0}
    width = max(len(r.scores) for r in learned)
    hist = [0] * (width + 1)
    for r in learned:
        hist[min(r.accepted, width)] += 1
    n = len(learned)
    misses = sum(1 for r in learned if r.accepted == 0)
    # Miss after miss, within one session (consecutive learned rounds of a known session).
    prev: dict = {}
    pairs = after_miss = 0
    for r in learned:
        if r.session is None:
            continue
        p = prev.get(r.session)
        if p is not None and p.accepted == 0:
            pairs += 1
            after_miss += r.accepted == 0
        prev[r.session] = r
    depth = []
    for j in range(width):
        reached = [r for r in learned if r.accepted >= j and len(r.scores) > j]
        if not reached:
            break
        ok = sum(1 for r in reached if r.accepted > j)
        depth.append({"position": j + 1, "reached": len(reached), "accept_rate": ok / len(reached),
                      "mean_score": sum(r.scores[j] for r in reached) / len(reached)})
    landed = [r.accepted for r in learned if r.accepted > 0]
    full = sum(1 for r in learned if r.accepted == len(r.scores))
    return {"learned_rounds": n, "accepted_histogram": hist, "first_miss_rate": misses / n,
            "miss_after_miss": after_miss / pairs if pairs else None, "miss_after_miss_pairs": pairs,
            "mean_accepted_given_hit": sum(landed) / len(landed) if landed else 0.0,
            "full_accept_rate": full / n, "mean_proposed": sum(len(r.scores) for r in learned) / n,
            "depth": depth}


# ---------------------------------------------------------------- sweep

def sweep_candidates() -> list[str]:
    th = [round(0.3 + 0.05 * i, 2) for i in range(9)]  # 0.30 .. 0.70
    multi = [0.4, 0.45, 0.5, 0.55, 0.6]
    out = [f"fixed:{s}/fixed:{m}" for s in th for m in multi]
    out += [f"survival:{c}/fixed:0.5" for c in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5)]
    out += [f"fixed:0.4+survival:{c}/fixed:0.5+survival:{c}" for c in (0.1, 0.2, 0.3)]
    out += [f"ramp:{t0},{d}/fixed:0.5" for t0 in (0.3, 0.35, 0.4) for d in (0.01, 0.02, 0.03, 0.05)]
    out += [f"ramp:{t0},{d}/ramp:{t0 + 0.1:.2f},{d}" for t0 in (0.3, 0.35, 0.4) for d in (0.02, 0.05)]
    out += [f"fixed:0.4+cap:{n}/fixed:0.5" for n in (5, 6, 7, 8)]
    out += [f"fixed:0.4/fixed:0.5+cap:{n}" for n in (4, 5, 6)]
    return out


def sweep(fixtures, candidates, reference, costs, c1="c1", guard=("c6", "25k"), floor=-0.5, row_c1=None,
          row_c6=None, legacy_sessions=1) -> list[dict]:
    rows = []
    for spec in candidates:
        res = evaluate(fixtures, Policy.parse(spec), reference, costs, row_c1, row_c6, legacy_sessions)
        if c1 not in res:
            raise SystemExit(f"sweep needs a fixture named {c1!r} (have {sorted(fixtures)})")
        guards = {g: res[g]["prediction"]["delta_pct"] for g in guard if g in res}
        ok = all(v >= floor for v in guards.values())
        rows.append({"policy": spec, "c1_tok_s": res[c1]["prediction"]["tok_s"],
                     "c1_delta_pct": res[c1]["prediction"]["delta_pct"], "guards": guards, "ok": ok,
                     "inexact": sum(r["inexact_rounds"] for r in res.values()),
                     "cut_below_accepted": sum(r["cut_below_accepted"] for r in res.values())})
    rows.sort(key=lambda r: (not r["ok"], -r["c1_tok_s"]))
    return rows


# ---------------------------------------------------------------- CLI

def per_session(rounds: list[Round]) -> list[dict]:
    out: dict = {}
    for r in rounds:
        key = (r.phase, r.session)
        d = out.setdefault(key, {"fixture": r.phase, "session": r.session, "prompt": r.prompt, "rounds": 0,
                                 "learned": 0, "lookup": 0, "proposed": 0, "accepted": 0, "tokens": 0})
        d["rounds"] += 1
        if r.source in ("learned", "lookup"):
            d[r.source] += 1
            d["proposed"] += r.kept
            d["accepted"] += r.accepted
        d["tokens"] += r.accepted + 1
    return list(out.values())


def timing_summary(timings: list[StepTiming]) -> dict:
    out: dict = {}
    for t in timings:
        out.setdefault(t.phase, []).append(t)
    return {k: {"windows": len(v), "sessions": sum(t.sessions for t in v) / len(v),
                "base_rows": sum(t.base_rows for t in v) / len(v),
                "draft_width": sum(t.draft_width for t in v) / len(v),
                "step_ms": sum(t.step_ms for t in v) / len(v)} for k, v in out.items()}


def metrics_steps(pairs: list[str]) -> dict:
    """NAME=FILE /metrics snapshots taken after each phase, in phase order -> decode steps per phase."""
    out, prev = {}, 0
    for p in pairs:
        name, _, path = p.partition("=")
        m = json.loads(Path(path).read_text())
        total = int(m.get("spec_k_solo_steps", 0)) + int(m.get("spec_k_multi_steps", 0))
        out[name] = total - prev
        prev = total
    return out


def self_test() -> int:
    import unittest
    here = Path(__file__).resolve()
    tests = here.parents[3] / "tests"
    sys.path.insert(0, str(here.parent))
    suite = unittest.defaultTestLoader.discover(str(tests), pattern="test_confidence_replay.py")
    return 0 if unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful() else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("log", nargs="?", type=Path, help="server log with draft-confidence lines (.gz ok)")
    ap.add_argument("--phases", type=Path, help="arm .meta with phase_start_<name>/phase_<name> <iso> markers")
    ap.add_argument("--keep-other", action="store_true", help="also report rounds outside any phase (boot warm-up)")
    ap.add_argument("--group", choices=("phase", "prompt", "none"), default="phase",
                    help="fixture = phase (needs --phases), prompt length bucket, or one fixture 'all'")
    ap.add_argument("--policy", action="append", default=[], help=f"policy to replay (default {PRODUCTION})")
    ap.add_argument("--reference", default=PRODUCTION,
                    help="policy whose replayed rows/step match the S_ref step time ('trace' = as recorded)")
    ap.add_argument("--cost", action="append", default=[], metavar="NAME=STEP_MS:ROW_MS")
    ap.add_argument("--row-ms-c1", type=float, help="ms per verify row on solo fixtures (default 1.0)")
    ap.add_argument("--row-ms-c6", type=float, help="ms per verify row on multi-session fixtures (default 0.9)")
    ap.add_argument("--calibrate-from-log", action="store_true",
                    help="S_ref = this log's step-timing per phase and reference = the trace itself")
    ap.add_argument("--legacy-sessions", type=int, default=1, help="sessions assumed for legacy lines")
    ap.add_argument("--sweep", action="store_true", help="rank candidate policies by predicted C1 tok/s")
    ap.add_argument("--c1", default="c1")
    ap.add_argument("--guard", default="c6,25k", help="fixtures that must stay >= --floor percent")
    ap.add_argument("--floor", type=float, default=-0.5)
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--histogram", action="store_true")
    ap.add_argument("--per-session", action="store_true")
    ap.add_argument("--metrics", nargs="*", default=[], metavar="NAME=FILE",
                    help="/metrics snapshots after each phase (in order): decode-step cross-check")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args(argv)
    if a.self_test:
        return self_test()
    if a.log is None:
        ap.error("log required")
    rounds, timings = read_log(a.log)
    if not rounds:
        print("no draft-confidence lines", file=sys.stderr)
        return 1
    if a.group == "phase" and a.phases:
        phases = read_phases(a.phases)
        assign_phases(rounds, phases)
        assign_phases(timings, phases)
        if not a.keep_other:
            rounds = [r for r in rounds if r.phase != "other"]
    elif a.group == "prompt":
        for r in rounds:
            r.phase = f"prompt{round((r.prompt or 0) / 1000)}k" + ("-solo" if r.is_solo(a.legacy_sessions) else "")
    fixtures = by_fixture(rounds)
    costs = {}
    for c in a.cost:
        name, _, v = c.partition("=")
        s, _, r = v.partition(":")
        costs[name] = Cost(float(s), float(r))
    reference = None if a.reference == "trace" else Policy.parse(a.reference)
    tsum = timing_summary(timings)
    if a.calibrate_from_log:
        reference = None
        for name, t in tsum.items():
            if name in fixtures:
                row = costs[name].row_ms if name in costs else cost_for(name, {}, t["sessions"], a.row_ms_c1,
                                                                        a.row_ms_c6).row_ms
                costs[name] = Cost(t["step_ms"], row)
    report: dict = {"fixtures": sorted(fixtures), "legacy_lines": sum(r.legacy for r in rounds),
                    "reference": a.reference if not a.calibrate_from_log else "trace", "step_timing": tsum}
    trace_rep = {n: replay(rs, None, n, a.legacy_sessions) for n, rs in fixtures.items()}
    report["trace"] = {n: r.as_dict() for n, r in trace_rep.items()}
    traced_policies = sorted({r.policy for r in rounds if r.policy is not None})
    if traced_policies:
        checked, bad = policy_mismatches(rounds, a.legacy_sessions)
        report["policy_check"] = {"policies": traced_policies, "checked": checked, "mismatches": bad}
    if a.metrics:
        report["metrics_decode_steps"] = metrics_steps(a.metrics)
    for spec in a.policy or [PRODUCTION]:
        report.setdefault("policies", {})[spec] = evaluate(fixtures, Policy.parse(spec), reference, costs,
                                                           a.row_ms_c1, a.row_ms_c6, a.legacy_sessions)
    if a.histogram:
        report["histogram"] = {n: histogram(rs) for n, rs in fixtures.items()}
    if a.per_session:
        report["per_session"] = per_session(rounds)
    if a.sweep:
        report["sweep"] = sweep(fixtures, sweep_candidates(), reference, costs, a.c1,
                                tuple(g for g in a.guard.split(",") if g), a.floor, a.row_ms_c1, a.row_ms_c6,
                                a.legacy_sessions)
    if a.json:
        print(json.dumps(report, indent=1, default=str))
        return 0
    print_report(report, a.top)
    return 0


def print_report(rep: dict, top: int):
    print(f"fixtures: {', '.join(rep['fixtures'])}; legacy lines: {rep['legacy_lines']}; reference: {rep['reference']}")
    if rep["legacy_lines"]:
        print("  legacy lines have no session/step: each is its own step; multi-session rows per step are unknown")
    print("\ntrace as recorded:")
    print(f"  {'fixture':<12} {'steps':>6} {'learned':>7} {'lookup':>6} {'target':>6} {'prop/rd':>7} {'acc/rd':>6} "
          f"{'tok/step':>8} {'rows/step':>9} {'sess':>5} {'gated':>5}")
    for n, r in rep["trace"].items():
        print(f"  {n:<12} {r['steps']:>6} {r['rounds'].get('learned', 0):>7} {r['rounds'].get('lookup', 0):>6} "
              f"{r['rounds'].get('target', 0):>6} {r['learned_proposed_per_round']:>7.2f} "
              f"{r['learned_accepted_per_round']:>6.2f} {r['tokens_per_step']:>8.2f} {r['rows_per_step']:>9.2f} "
              f"{r['sessions_per_step']:>5.2f} {r['gated_learned_rounds']:>5}")
    if any(r["gated_learned_rounds"] for r in rep["trace"].values()):
        print("  gated > 0: the trace boot ran with a threshold above 0; rounds it cut are lower bounds for wider policies")
    if rep.get("policy_check"):
        pc = rep["policy_check"]
        print(f"  policy check ({', '.join(pc['policies'])}): {pc['checked']} learned rounds, "
              f"{pc['mismatches']} where kept != the policy's keep on the traced scores")
    if rep.get("metrics_decode_steps"):
        print("  /metrics decode steps per phase:", rep["metrics_decode_steps"])
    if rep["step_timing"]:
        print("  step-timing (>= 2 sessions):", {k: {kk: round(vv, 2) for kk, vv in v.items()}
                                                for k, v in rep["step_timing"].items()})
    for spec, res in rep.get("policies", {}).items():
        print(f"\npolicy {spec}:")
        print(f"  {'fixture':<12} {'prop/rd':>7} {'acc/rd':>6} {'tok/step':>8} {'rows/step':>9} {'step ms':>8} "
              f"{'tok/s':>7} {'vs ref':>7} {'cut':>5} {'inexact':>7}")
        for n, r in res.items():
            p = r["prediction"]
            print(f"  {n:<12} {r['learned_proposed_per_round']:>7.2f} {r['learned_accepted_per_round']:>6.2f} "
                  f"{r['tokens_per_step']:>8.2f} {r['rows_per_step']:>9.2f} {p['step_ms']:>8.2f} {p['tok_s']:>7.1f} "
                  f"{p['delta_pct']:>+6.2f}% {r['cut_below_accepted']:>5} {r['inexact_rounds']:>7}")
    for n, h in rep.get("histogram", {}).items():
        if not h.get("learned_rounds"):
            continue
        mam = "-" if h["miss_after_miss"] is None else f"{100 * h['miss_after_miss']:.1f} %"
        print(f"\nhistogram {n}: {h['learned_rounds']} learned rounds, first-miss {100 * h['first_miss_rate']:.1f} %, "
              f"miss after miss {mam} "
              f"({h['miss_after_miss_pairs']} pairs), mean accepted | hit {h['mean_accepted_given_hit']:.2f}, "
              f"full accept {100 * h['full_accept_rate']:.1f} %")
        tot = h["learned_rounds"]
        print("  accepted: " + "  ".join(f"{i}:{c} ({100 * c / tot:.1f}%)" for i, c in enumerate(h["accepted_histogram"])))
        print("  position  reached  accept   mean score")
        for d in h["depth"]:
            print(f"  {d['position']:>8} {d['reached']:>8} {d['accept_rate']:>7.3f} {d['mean_score']:>10.3f}")
    if rep.get("per_session"):
        print("\nper session:")
        for s in rep["per_session"]:
            print(f"  {s['fixture']:<12} session {s['session']} prompt {s['prompt']} rounds {s['rounds']} "
                  f"(learned {s['learned']}, lookup {s['lookup']}) proposed {s['proposed']} accepted {s['accepted']} "
                  f"tokens {s['tokens']}")
    if rep.get("sweep"):
        print(f"\nsweep (top {top}; ok = guards >= floor):")
        for r in rep["sweep"][:top]:
            g = " ".join(f"{k} {v:+.2f}%" for k, v in r["guards"].items())
            print(f"  {'ok ' if r['ok'] else 'NO '} {r['policy']:<44} C1 {r['c1_tok_s']:.1f} tok/s "
                  f"({r['c1_delta_pct']:+.2f}%) {g} cut {r['cut_below_accepted']} inexact {r['inexact']}")


if __name__ == "__main__":
    sys.exit(main())
