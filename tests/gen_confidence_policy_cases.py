#!/usr/bin/env python3
"""Write tests/confidence_policy_cases.json: gate-policy cases whose kept lengths `confidence_replay.Policy` computed.

The engine's evaluator (`src/confidence_policy.rs`, `matches_the_python_replay_fixture`) must give the same kept length
for every case; `tests/test_confidence_policy_cases.py` checks the file still matches the Python tool. Scores are stored
as text (what the trace prints): `f32` cases are shortest f32 decimals of sigmoid outputs (the engine's own values),
the rest are decimals chosen to land exactly on thresholds, 0 and 1.

  python3 tests/gen_confidence_policy_cases.py            # rewrite the fixture (deterministic, seed 20261207)
"""
import json
import math
import random
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks" / "harness" / "analysis"))
import confidence_replay as cr  # noqa: E402

OUT = ROOT / "tests" / "confidence_policy_cases.json"
SEED = 20261207
GRID = [0.0, 0.05, 0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0]


def f32(x: float) -> float:
    return struct.unpack("f", struct.pack("f", x))[0]


def f32_text(x: float) -> str:
    """Shortest decimal that reads back as the same f32 (Rust's `{:?}` of an f32 has this value)."""
    v = f32(x)
    for p in range(1, 10):
        t = "%.*g" % (p, v)
        if f32(float(t)) == v:
            return t
    raise AssertionError(v)


def component(rng: random.Random) -> str:
    kind = rng.choice(["fixed", "fixed", "survival", "survival", "depth", "ramp", "cap"])
    if kind == "fixed":
        return f"fixed:{rng.choice(GRID[1:-1] + [round(rng.random(), 3)])}"
    if kind == "survival":
        return f"survival:{rng.choice([0.0, 0.05, 0.1, 0.2, 0.25, 0.3, 0.5, 1.0, round(rng.random(), 3)])}"
    if kind == "depth":
        return "depth:" + ",".join(str(rng.choice(GRID)) for _ in range(rng.randint(1, 4)))
    if kind == "ramp":
        return f"ramp:{rng.choice([0.3, 0.35, 0.4])},{rng.choice([0.01, 0.02, 0.03, 0.05, 0.1, 0.3])}"
    return f"cap:{rng.randint(0, 10)}"


def side(rng: random.Random) -> str:
    if rng.random() < 0.08:
        return "none"
    return "+".join(component(rng) for _ in range(rng.choice([1, 1, 1, 2, 2, 3])))


def scores(rng: random.Random, kind: str) -> list[str]:
    width = rng.choice([0, 1, 1, 2]) if rng.random() < 0.1 else rng.randint(1, 16)
    if kind == "f32":
        out = []
        for _ in range(width):
            logit = rng.choice([rng.uniform(-1, 6), rng.uniform(-1, 6), rng.uniform(-6, 8), rng.uniform(-1, 1), 30.0, -30.0])
            out.append(f32_text(1.0 / (1.0 + math.exp(-logit))))
        return out
    return [repr(rng.choice(GRID if rng.random() < 0.3 else GRID[9:]) if rng.random() < 0.7
                 else round(rng.random(), rng.choice([2, 3, 6]))) for _ in range(width)]


def main() -> int:
    rng = random.Random(SEED)
    named = ["survival:0.25/fixed:0.5", "fixed:0.4+survival:0.2/fixed:0.5+survival:0.2", "fixed:0.55/fixed:0.55",
             "fixed:0.4/fixed:0.5", "none"] + cr.sweep_candidates()
    cases = []
    for i in range(480):
        if i < 240:
            spec = named[i % len(named)]
        else:
            spec = side(rng) if rng.random() < 0.3 else f"{side(rng)}/{side(rng)}"
        kind = "f32" if i % 2 == 0 else "decimal"
        text = scores(rng, kind)
        solo = rng.random() < 0.5
        keep = cr.Policy.parse(spec).keep([float(t) for t in text], solo)
        cases.append({"policy": spec, "solo": solo, "scores": text, "f32": kind == "f32", "keep": keep})
    doc = {"generator": "tests/gen_confidence_policy_cases.py", "seed": SEED,
           "semantics": "keep = confidence_replay.Policy.parse(policy).keep([float(s) for s in scores], solo)",
           "cases": cases}
    OUT.write_text(json.dumps(doc, indent=0) + "\n")
    print(f"{OUT.relative_to(ROOT)}: {len(cases)} cases")
    return 0


if __name__ == "__main__":
    sys.exit(main())
