#!/usr/bin/env python3
"""Fail on live pre-rename White Whale names (docs/notes/rename-white-whale-2026-12-09.md, stages 2 and 3).

    tools/check_names.py [ROOT]      list live mentions of the old names (exit 1 if any)
    tools/check_names.py -v [ROOT]   also list the skipped historical files and the allowed sites

Checked tokens (tracked and untracked, not ignored, files):
  ds4-flash-rs       the old crate / binary / directory name. NOT an image tag: `ds4-flash-rs:<tag>` names a historical
                     image that reports, arm strings and pinned profiles measured, and stays valid
  ds4_flash_rs       the old crate ident (symbol paths)
  libds4             the old native library (now libwhitewhale.a)
  dsv41-flash-rust   the old workstation model id (now a deprecated alias) and container name

Allowed without a listing: the deprecated prefix-tier default `.cache/ds4-flash-rs/` (kept one release cycle, the live
tier is there) and the deprecated binary symlink path `bin/ds4-flash-rs`. Everything else needs an ALLOW entry (file and
token, with the reason) or must sit under a HISTORICAL path. The native `ds_*` / `ds4_*` C symbols, the `DS4KV004`
magic, `ds4-*` worktree names, the vLLM recipe's `dsv41-flash-exl3` and the legacy env prefix alias (tools/env_rename.py)
are out of scope on purpose.
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

TOKEN = re.compile(r"ds4-flash-rs(?!:)|ds4_flash_rs|libds4|dsv41-flash-rust")
# Deprecated sites that may appear anywhere (one release cycle; see the rename note).
DEPRECATED_SITE = re.compile(r"\.cache/ds4-flash-rs\b|bin/ds4-flash-rs\b")

# Historical records keep the names they were written with.
HISTORICAL = ("benchmarks/reports/", "benchmarks/results/", "benchmarks/agent-followups/measurements/",
              "benchmarks/micro/first-revision.patch", "docs/notes/", "benchmarks/experiment-ledger.md")

# path -> (tokens allowed there, why). Deprecated aliases are listed here so that removing them later is one grep.
ALLOW = {
    "tools/check_names.py": ({"ds4-flash-rs", "ds4_flash_rs", "libds4", "dsv41-flash-rust"}, "this checker"),
    "tools/env_rename.py": ({"ds4-flash-rs", "libds4"}, "documents the identifiers the env rename never touches"),
    "tests/test_ww_env.py": ({"ds4-flash-rs", "libds4", "dsv41-flash-rust"}, "env_rename preservation fixture"),
    "tests/test_names.py": ({"ds4-flash-rs", "ds4_flash_rs", "libds4", "dsv41-flash-rust"}, "tests of this checker and the aliases"),
    "tests/test_warm_bracket.py": ({"dsv41-flash-rust"}, "legacy production container test"),
    "benchmarks/harness/lib.sh": ({"dsv41-flash-rust"}, "legacy production container (one release cycle)"),
    "tools/ww": ({"dsv41-flash-rust"}, "ww up / status replace the legacy production container (one release cycle)"),
    "tests/test_portability.py": ({"dsv41-flash-rust"}, "legacy production container test"),
    "tests/test_ww.py": ({"dsv41-flash-rust"}, "legacy production container test"),
    "benchmarks/harness/warm_bracket.sh": ({"dsv41-flash-rust"}, "legacy production container (one release cycle)"),
    "benchmarks/harness/clear_mode3_hang.sh": ({"dsv41-flash-rust"}, "legacy production container in the runner log"),
    "benchmarks/harness/README.md": ({"dsv41-flash-rust"}, "documents the legacy production container"),
    "benchmarks/harness/perf_capture.sh": ({"ds4-flash-rs"}, "process name of pre-stage-3 images"),
    "benchmarks/harness/hang/hang_stacks.sh": ({"ds4-flash-rs", "ds4_flash_rs"}, "binary / crate of pre-stage-3 images"),
    "benchmarks/harness/hang/sidecar_dump.sh": ({"ds4-flash-rs"}, "binary of pre-stage-3 images"),
    "benchmarks/harness/analysis/nsys_callchains.py": ({"ds4_flash_rs"}, "crate ident in pre-stage-3 captures"),
    "benchmarks/harness/confidence_trace_boot.sh": ({"ds4-flash-rs"}, "names the pre-stage-3 build output"),
    "deploy/tag-alias.sh": ({"ds4-flash-rs"}, "tags the deprecated image alias"),
    "Dockerfile": ({"ds4-flash-rs"}, "deprecated binary symlink"),
    "deploy/Dockerfile.source": ({"ds4-flash-rs"}, "deprecated binary symlink"),
    "tools/configuration.toml": ({"dsv41-flash-rust"}, "documents the legacy production container"),
    "CONFIGURATION.md": ({"dsv41-flash-rust"}, "generated from tools/configuration.toml"),
    "docs/names.md": ({"dsv41-flash-rust", "ds4-flash-rs", "libds4"}, "the names table documents the old names"),
    "docs/workstation.md": ({"dsv41-flash-rust"}, "names the deprecated workstation alias id"),
    "BENCHMARKS.md": ({"dsv41-flash-rust"}, "names the container the comparison ran against"),
    "docs/engine.md": ({"ds4-flash-rs"}, "names the deprecated aliases"),
    "src/prefix.rs": ({"ds4-flash-rs"}, "comment on the prefix-tier migration"),
    "src/main.rs": ({"ds4-flash-rs"}, "deprecated binary symlink name, dropped as the image entrypoint's own name"),
    "ww-top/src/config.rs": ({"ds4-flash-rs"}, "deprecated binary symlink name of a serving engine process"),
}


def tree_files(root: Path) -> list[str]:
    r = subprocess.run(["git", "-C", str(root), "ls-files", "-co", "--exclude-standard"],
                       capture_output=True, text=True, check=True)
    return sorted(set(r.stdout.split()))


def hits(text: str) -> list[tuple[int, str]]:
    out = []
    for i, line in enumerate(text.splitlines(), 1):
        line = DEPRECATED_SITE.sub("", line)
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
