#!/usr/bin/env python3
"""C6 output digests of every session Y arm against session X's oldest-eviction control C1 (production c7d35c8,
r82 digests): any key holding *sha256* outside the prompt / original fields, per wave and agent."""
import json, sys
from pathlib import Path

S = Path(__file__).resolve().parent


def digests(path):
    out = []
    def walk(x, where):
        if isinstance(x, dict):
            for k, v in x.items():
                if "sha256" in k and isinstance(v, str) and not k.startswith(("original", "prompt")):
                    out.append((where + "." + k, v[:12]))
                else:
                    walk(v, where + "." + k)
        elif isinstance(x, list):
            for i, v in enumerate(x):
                walk(v, f"{where}[{i}]")
    for i, line in enumerate(open(path)):
        if line.strip():
            walk(json.loads(line), f"line{i}")
    return out


ref = digests(S.parent / "session-x-20261213" / "C1" / "runs" / "c6.jsonl")
print("reference digests:", len(ref))
for a in ["C1", "A1", "T1", "C2f", "A2f", "T2"]:
    d = digests(S / a / "runs" / "c6.jsonl")
    print(a, "digests", len(d), "equal to session X C1:", d == ref)
