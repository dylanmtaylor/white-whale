#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Scratch copy of a vLLM recipe compose file for the drafter-diff probe (plans/drafter-diff-probe.md).

    make_compose.py SRC DST [--env K=V ...]

SRC is the vLLM recipe's compose file (service dsv41-flash-exl3; on the benchmark workstation the generated
dsv41-flash-exl3.yml, docs/workstation.md) and stays untouched. DST is the same file with:
- `--logits-processors force_tokens:ForceTokens` added to the serve command (after `--speculative-config`);
- this directory mounted read-only at /opt/drafter_diff, and PYTHONPATH=/opt/drafter_diff;
- optional extra environment values (arm V2: DS41_FP8_LMHEAD=0 DS41_FP8AR=0).

The edit is textual and checked: each anchor must occur exactly once in the copy, or the script exits non-zero.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def once(text: str, anchor: str, replacement: str) -> str:
    n = text.count(anchor)
    if n != 1:
        raise SystemExit(f"anchor {anchor!r} found {n} times in the compose file")
    return text.replace(anchor, replacement)


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    src, dst = Path(sys.argv[1]).expanduser(), Path(sys.argv[2])
    env = [a for a in sys.argv[3:] if a != "--env"]
    text = src.read_text()
    spec = "--speculative-config '"
    text = once(text, spec, "--logits-processors force_tokens:ForceTokens\n      " + spec)
    mount = "    volumes:\n"
    text = once(text, mount, f"{mount}      - {HERE}:/opt/drafter_diff:ro\n")
    environment = "    environment:\n"
    if "PYTHONPATH" in text:
        raise SystemExit("the compose file already sets PYTHONPATH: edit the copy by hand")
    text = once(text, environment, f"{environment}      PYTHONPATH: /opt/drafter_diff\n")
    lines = text.splitlines(keepends=True)
    for k, v in (a.split("=", 1) for a in env):
        hits = [i for i, line in enumerate(lines) if line.startswith(f"      {k}:")]
        if len(hits) > 1:
            raise SystemExit(f"{k} is set {len(hits)} times in the compose file")
        new = f'      {k}: "{v}"\n'
        if hits:
            lines[hits[0]] = new  # replace the generated value
        else:
            lines.insert(lines.index(environment) + 1, new)
    dst.write_text("".join(lines))
    print(dst)


if __name__ == "__main__":
    main()
