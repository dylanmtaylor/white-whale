#!/usr/bin/env python3
"""Convert a Diffbot recipe host-expert plan (EXL3_HOST_EXPERTS) into an engine cold plan (WW_COLD_PLAN).

usage: convert_recipe_plan.py <recipe plan.json> --out plans/<name>.json [--command]

The recipe plan maps `language_model.model.layers.<L>.ffn.experts` to the expert ids vLLM keeps in pinned host
RAM; layers 40-42 (the DSpark drafter) are empty there. The engine plan keeps backbone layers 0-39 in the same
order, {"source": ..., "cold": {"<L>": [ids]}}, written with json.dumps defaults and no trailing newline.

- `plans/cold-agent30.json` is this conversion of the 1017 recipe's `plan-1017-agent30-c512.json` (the source
  string without `--command`; the tool reproduces that file byte for byte).
- `plans/cold-agent30-1214.json` is the conversion of the 1214 recipe's `plan-1214-agent30-c512.json` with
  `--command`, which appends the command line to the source string.

The ids are ranked by the routing of the pack the plan belongs to; a plan of one pack does not fit the other.
"""
import argparse
import json
import re
import sys
from pathlib import Path

LAYERS = 40
EXPERTS = 384
KEY = re.compile(r"(?:language_model\.)?model\.layers\.(\d+)\.ffn\.experts")


def convert(plan, name, command=None):
    """Recipe plan dict -> engine plan dict (backbone layers 0-39)."""
    cold = {}
    for key, ids in plan.items():
        m = KEY.fullmatch(key)
        if not m:
            raise ValueError(f"unexpected plan key {key!r}")
        layer = int(m[1])
        if layer >= LAYERS:
            if ids:
                raise ValueError(f"{key}: drafter layer {layer} has host experts; the engine plan covers 0-{LAYERS - 1}")
            continue
        if not all(isinstance(e, int) and 0 <= e < EXPERTS for e in ids) or len(set(ids)) != len(ids):
            raise ValueError(f"{key}: expert ids must be distinct integers in 0..{EXPERTS - 1}")
        cold[layer] = ids
    if sorted(cold) != list(range(LAYERS)):
        raise ValueError(f"the plan must list every backbone layer 0-{LAYERS - 1}")
    source = f"diffbot recipe {name} (cold experts in host RAM), backbone layers 0-{LAYERS - 1}"
    if command:
        source += f"; built with: {command}"
    return {"source": source, "cold": {str(layer): cold[layer] for layer in range(LAYERS)}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("plan", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--command", action="store_true", help="record the command line in the source string")
    args = ap.parse_args(argv)
    plan = json.loads(args.plan.read_text())
    command = None
    if args.command:
        command = "python3 tools/convert_recipe_plan.py <pack>/recipe/plans/{} --out {} --command".format(
            args.plan.name, args.out.as_posix())
    out = convert(plan, args.plan.name, command)
    args.out.write_text(json.dumps(out))
    total = sum(len(v) for v in out["cold"].values())
    print(f"{args.out}: {total} cold experts over {LAYERS} layers", file=sys.stderr)


if __name__ == "__main__":
    main()
