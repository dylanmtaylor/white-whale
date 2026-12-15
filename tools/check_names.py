#!/usr/bin/env python3
"""Fail on live pre-rename White Whale names (docs/names.md; docs/notes/rename-white-whale-2026-12-09.md).

    tools/check_names.py [ROOT]      list live mentions of the old names (exit 1 if any)
    tools/check_names.py -v [ROOT]   also list the skipped historical files and the allowed sites

Checked tokens (tracked and untracked, not ignored, files):
  ds4-flash-rs       the old crate / binary / directory name, the old prefix-tier path `~/.cache/ds4-flash-rs/prefix`
                     and the binary symlink. NOT an image tag: `ds4-flash-rs:<tag>` names a historical image that
                     reports, arm strings and pinned profiles measured, and stays valid
  ds4_flash_rs       the old crate ident (symbol paths)
  libds4             the old native library (now libwhitewhale.a)
  dsv41-flash-rust   the old workstation model id and production container name

Every deprecated alias of the 2026-12-09 rename was retired on 2026-12-15, so these names are live defects everywhere
except historical records (HISTORICAL) and the few files that must name them (ALLOW: file, tokens and the reason).
The native `ds_*` / `ds4_*` C symbols, the `DS4KV004` magic, `ds4-*` worktree names, the vLLM recipe's
`dsv41-flash-exl3` and the retired env prefix (tools/env_rename.py --check guards it) are out of scope on purpose.
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

TOKEN = re.compile(r"ds4-flash-rs(?!:)|ds4_flash_rs|libds4|dsv41-flash-rust")

# Historical records keep the names they were written with.
HISTORICAL = ("benchmarks/reports/", "benchmarks/results/", "benchmarks/agent-followups/measurements/",
              "benchmarks/micro/first-revision.patch", "docs/notes/", "benchmarks/experiment-ledger.md",
              "CHANGELOG.md")

# path -> (tokens allowed there, why).
ALLOW = {
    "tools/check_names.py": ({"ds4-flash-rs", "ds4_flash_rs", "libds4", "dsv41-flash-rust"}, "this checker"),
    "tools/env_rename.py": ({"ds4-flash-rs", "libds4"}, "documents the identifiers the converter never touches"),
    "tests/test_ww_env.py": ({"ds4-flash-rs", "libds4", "dsv41-flash-rust"}, "env_rename preservation fixture"),
    "tests/test_names.py": ({"ds4-flash-rs", "ds4_flash_rs", "libds4", "dsv41-flash-rust"},
                            "tests of this checker and of the retired aliases"),
    "tests/test_warm_bracket.py": ({"dsv41-flash-rust"}, "asserts the retired container is not production"),
    "tests/test_portability.py": ({"dsv41-flash-rust"}, "asserts the retired container is not production"),
    "tests/test_ww.py": ({"dsv41-flash-rust"}, "asserts the retired container is not production"),
    "docs/names.md": ({"dsv41-flash-rust", "ds4-flash-rs", "libds4"}, "the history of the old names"),
    "BENCHMARKS.md": ({"dsv41-flash-rust"}, "names the container the comparison ran against"),
}


def tree_files(root: Path) -> list[str]:
    r = subprocess.run(["git", "-C", str(root), "ls-files", "-co", "--exclude-standard"],
                       capture_output=True, text=True, check=True)
    return sorted(set(r.stdout.split()))


def hits(text: str) -> list[tuple[int, str]]:
    out = []
    for i, line in enumerate(text.splitlines(), 1):
        out += [(i, m.group(0)) for m in TOKEN.finditer(line)]
    return out


def check(root: Path, verbose: bool = False) -> list[str]:
    bad, historical, allowed = [], 0, []
    for rel in tree_files(root):
        p = root / rel
        if not p.is_file() or p.is_symlink():
            continue
        try:
            text = p.read_text()
        except UnicodeDecodeError:
            continue
        found = hits(text)
        if not found:
            continue
        if rel.startswith(HISTORICAL):
            historical += 1
            continue
        ok, why = ALLOW.get(rel, (set(), ""))
        for i, t in found:
            if t in ok:
                allowed.append(f"{rel}:{i}: {t} ({why})")
            else:
                bad.append(f"{rel}:{i}: {t}")
    if verbose:
        print(f"skipped {historical} historical files", file=sys.stderr)
        for a in allowed:
            print(f"allowed {a}", file=sys.stderr)
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", nargs="?", default=".")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    root = Path(subprocess.run(["git", "-C", a.root, "rev-parse", "--show-toplevel"],
                               capture_output=True, text=True, check=True).stdout.strip())
    bad = check(root, a.verbose)
    for b in bad:
        print(b)
    print(f"check_names: {len(bad)} live pre-rename names", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
