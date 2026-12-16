#!/usr/bin/env python3
"""Rename White Whale environment variables between the retired `DS4_` prefix and `WW_`.

    tools/env_rename.py FILE...              print FILE with every DS4_X env token rewritten to WW_X
    tools/env_rename.py -i FILE...           rewrite the files in place
    tools/env_rename.py --reverse [-i] FILE  WW_X -> DS4_X (e.g. to replay a recorded arm on an old image)
    tools/env_rename.py -                    filter stdin (env files, compose `environment:` blocks,
                                             `export A=1 B=2` lists, arm strings, prose)
    tools/env_rename.py --check [ROOT]       list DS4_ env tokens left in the tree (exit 1 if any)
    tools/env_rename.py --services FILE|-    also rename the engine compose service (historical copies):
                                             key `dsv41-flash-exl3:` -> `white-whale:`, other container
                                             references -> the harness container `white-whale-bench`

Only environment variable NAMES change. Untouched: C preprocessor macros that share the spelling
(`#ifdef DS4_RECIPE_PREFILL`, `-DDS4_FLASHINFER_PREFILL`, the macro-only `DS4_MXFP8_TILES_ONLY` and
`DS4_SELECTION_FIXTURE`), lower-case identifiers (`ds4_*`, `ds4-flash-rs`, `libds4.a`), file magics
(`DS4KV004`). Since 2026-12-15 the engine no longer reads `DS4_X` (docs/names.md): a historical file (recorded
arm strings, the r3 / r75 session scripts the harness replays) must be converted before it runs against a current
image, and `--reverse` converts back for an image from before 2026-12-09. `--check` keeps the retired names out of
the live tree. See docs/notes/rename-white-whale-2026-12-09.md, "Stage 1b".
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

LEGACY, PREFIX = "DS4_", "WW_"
# Preprocessor macros that are not environment variables (never renamed).
MACRO_ONLY = {"DS4_MXFP8_TILES_ONLY", "DS4_SELECTION_FIXTURE"}
C_SUFFIXES = {".c", ".h", ".cc", ".cpp", ".cu", ".cuh", ".hpp"}
# A leading /* ... */ comment is allowed (the SPDX headers sit on line 1, before `#ifdef DS4_RECIPE_PREFILL`).
DIRECTIVE = re.compile(r"^\s*(?:/\*.*?\*/\s*)*#\s*(if|ifdef|ifndef|elif|define|undef|endif)\b")

# --check scope. Historical records keep the names they were run with; the env helpers and their tests name the
# retired spelling on purpose (to refuse it or to show that it is not read). docs/notes/benchmark-history.md is the pre-rename benchmark narrative
# (historical); BENCHMARKS.md was converted when the comparison work merged.
HISTORICAL = ("benchmarks/reports/", "benchmarks/results/", "benchmarks/agent-followups/measurements/",
              "benchmarks/micro/first-revision.patch", "docs/notes/benchmark-history.md", "CHANGELOG.md")
ALIAS_IMPL = ("src/env.rs", "src/env_registry", "native/env_flag.cu", "native/env_flag.cuh", "tools/ww_env.py",
              "tools/ww_env.sh", "tools/env_rename.py", "tests/test_ww_env.py", "tests/test_names.py", "tests/fixtures/",
              "docs/notes/rename-white-whale-2026-12-09.md", "docs/names.md",  # the rename history
              "docs/notes/code-review-ops-2026-12-13.md",  # a record that reviews the legacy alias (DS4_X, DS4_*)
              "docs/notes/review-transient-floor-and-draft-pinned-2026-12-15.md",  # a record naming a DS4_* test failure
              "ww-top/src/config.rs")  # ww-top key/base resolution: tests that the retired spelling is not read
OWNED_ELSEWHERE = ()


def token_re(src: str) -> re.Pattern:
    # A name: the prefix not preceded by a word character, then upper-case/digits/underscores; the
    # family wildcard `DS4_*`; or the bare prefix as a regex anchor (`grep -E '^DS4_'` env dumps).
    # `-eDS4_X` (docker/env-style flag glued to the name) counts too; `-DDS4_X` (a macro) does not.
    return re.compile(rf"(?:(?<![A-Za-z0-9_])|(?<=(?<![A-Za-z0-9_])-e)){src}(?:([A-Z0-9][A-Z0-9_]*)|(\*)|(?<=\^{src})(?![A-Za-z0-9_*]))")


def convert(text: str, reverse: bool = False, c_like: bool = False) -> str:
    src, dst = (PREFIX, LEGACY) if reverse else (LEGACY, PREFIX)
    pat = token_re(src)

    def sub(m: re.Match) -> str:
        name = m.group(0)
        if name in MACRO_ONLY or (src + (m.group(1) or "")) in MACRO_ONLY:
            return name
        if reverse and (LEGACY + (m.group(1) or "")) in MACRO_ONLY:
            return name
        return dst + (m.group(1) or m.group(2) or "")

    out = []
    for line in text.splitlines(keepends=True):
        keep = (c_like and DIRECTIVE.match(line)) or LINE_MARKER in line
        out.append(line if keep else pat.sub(sub, line))
    return "".join(out)


# Compose service / container rename (rename note, stage 2). The model pack path /mnt/models/dsv41-flash-exl3 and
# the vLLM recipe's model id share the spelling and are never touched: only a YAML service key, and a bare
# word not adjacent to a path separator, are rewritten.
OLD_SERVICE, SERVICE, BENCH_CONTAINER = "dsv41-flash-exl3", "white-whale", "white-whale-bench"
SERVICE_KEY = re.compile(rf"^(\s+){OLD_SERVICE}:(\s*(?:#.*)?)$", re.M)
SERVICE_WORD = re.compile(rf"(?<!switch )(?<![\w/.-]){OLD_SERVICE}(?![\w/.-])")


def convert_services(text: str) -> str:
    text = SERVICE_KEY.sub(rf"\g<1>{SERVICE}:\g<2>", text)
    return SERVICE_WORD.sub(BENCH_CONTAINER, text)


# A line carrying this marker keeps legacy names on purpose (e.g. arguments for a historical script).
LINE_MARKER = "ww-env: legacy"


def legacy_tokens(line: str, c_like: bool) -> list[str]:
    if (c_like and DIRECTIVE.match(line)) or LINE_MARKER in line:
        return []
    return [m.group(0) for m in token_re(LEGACY).finditer(line) if m.group(0) not in MACRO_ONLY]


def tree_files(root: Path) -> list[str]:
    r = subprocess.run(["git", "-C", str(root), "ls-files", "-co", "--exclude-standard"],
                       capture_output=True, text=True, check=True)
    return sorted(set(r.stdout.split()))


def classify(rel: str) -> str | None:
    if rel.startswith(HISTORICAL):
        return "historical"
    if rel.startswith(ALIAS_IMPL):
        return "alias"
    if rel in OWNED_ELSEWHERE:
        return "owned elsewhere"
    return None


def check(root: Path, verbose: bool) -> int:
    remaining, skipped = [], {}
    for rel in tree_files(root):
        p = root / rel
        try:
            text = p.read_text()
        except (UnicodeDecodeError, IsADirectoryError, FileNotFoundError):
            continue
        c_like = p.suffix in C_SUFFIXES
        hits = [(i, t) for i, line in enumerate(text.splitlines(), 1) for t in legacy_tokens(line, c_like)]
        if not hits:
            continue
        why = classify(rel)
        if why:
            skipped.setdefault(why, []).append((rel, len(hits)))
            continue
        remaining += [(rel, i, t) for i, t in hits]
    for rel, i, t in remaining:
        print(f"{rel}:{i}: {t}")
    for why, files in sorted(skipped.items()):
        n = sum(c for _, c in files)
        print(f"skipped ({why}): {len(files)} files, {n} tokens", file=sys.stderr)
        if verbose:
            for rel, c in files:
                print(f"    {rel}: {c}", file=sys.stderr)
    print(f"remaining DS4_ env tokens: {len(remaining)} in {len({r for r, _, _ in remaining})} files",
          file=sys.stderr)
    return 1 if remaining else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", help="files to convert ('-' = stdin)")
    ap.add_argument("-i", "--in-place", action="store_true")
    ap.add_argument("--reverse", action="store_true", help="WW_ -> DS4_")
    ap.add_argument("--check", nargs="?", const=".", metavar="ROOT", help="list remaining DS4_ tokens")
    ap.add_argument("-v", "--verbose", action="store_true", help="--check: list the skipped files")
    ap.add_argument("--services", action="store_true",
                    help="also rename the compose service dsv41-flash-exl3 (key -> white-whale, container -> white-whale-bench)")
    a = ap.parse_args(argv)
    if a.check is not None:
        root = Path(subprocess.run(["git", "-C", a.check, "rev-parse", "--show-toplevel"],
                                   capture_output=True, text=True, check=True).stdout.strip())
        return check(root, a.verbose)
    if not a.files:
        ap.error("no files (use '-' for stdin)")
    for f in a.files:
        if f == "-":
            new = convert(sys.stdin.read(), a.reverse)
            sys.stdout.write(convert_services(new) if a.services else new)
            continue
        p = Path(f)
        text = p.read_text()
        new = convert(text, a.reverse, p.suffix in C_SUFFIXES)
        if a.services:
            new = convert_services(new)
        if a.in_place:
            if new != text:
                p.write_text(new)
        else:
            sys.stdout.write(new)
    return 0


if __name__ == "__main__":
    sys.exit(main())
