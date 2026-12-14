#!/usr/bin/env python3
"""Check relative Markdown links and their anchors across the repository.

    python3 tools/check_links.py            report broken links (exit 1 if any)
    python3 tools/check_links.py FILE...    check only these Markdown files

Every `[text](target)` and `[label]: target` in a *.md file (outside fenced code blocks and code spans)
whose target is not a URL must resolve to an existing file or directory, relative to the linking file.
A `#fragment` on a Markdown target (or on the same file) must match a heading slug (GitHub rules: lower
case, punctuation dropped, spaces to dashes, `-1`, `-2`... for repeats) or an explicit `<a id/name>`.
Fragments on non-Markdown targets (e.g. `#L10`) are not checked. target/, .git/ and .claude/ (agent worktree clones) are skipped.
"""
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", "target", ".claude"}
# Files another branch adds; links to them are allowed until that branch merges (then drop the entry).
FORTHCOMING = {"API.md"}  # feature/direct-api

LINK = re.compile(r"(?<!\!)\[(?:[^\[\]]|\[[^\]]*\])*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
IMAGE = re.compile(r"!\[[^\]]*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
REFDEF = re.compile(r"^\s{0,3}\[[^\]]+\]:\s*<?(\S+?)>?(?:\s+.*)?$")
HEADING = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
HTML_ANCHOR = re.compile(r"<a\s+(?:[^>]*?\s)?(?:id|name)=[\"']([^\"']+)[\"']", re.I)
SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")


def strip_code(lines):
    """Yield (lineno, text) with fenced blocks removed and code spans blanked."""
    fence = None
    for i, line in enumerate(lines, 1):
        m = re.match(r"^\s{0,3}(`{3,}|~{3,})", line)
        if m:
            if fence is None:
                fence = m.group(1)[0] * len(m.group(1))
                continue
            if line.strip().startswith(fence):
                fence = None
                continue
        if fence is not None:
            continue
        yield i, re.sub(r"(`+)(?:(?!\1).)+?\1", lambda c: " " * len(c.group(0)), line)


def slugify(text: str) -> str:
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)  # link text only
    text = re.sub(r"<[^>]+>", "", text)
    text = text.replace("`", "").replace("*", "").replace("~~", "")
    text = re.sub(r"(?<![A-Za-z0-9])_+|_+(?![A-Za-z0-9])", "", text)  # emphasis underscores
    s = text.strip().lower()
    s = re.sub(r"[^\w\- ]", "", s)
    return s.replace(" ", "-")


_anchor_cache = {}


def anchors(path: Path):
    if path not in _anchor_cache:
        seen, out = {}, set()
        lines = path.read_text(errors="replace").splitlines()
        fence = None
        for line in lines:
            m = re.match(r"^\s{0,3}(`{3,}|~{3,})", line)
            if m:
                fence = None if fence and line.strip().startswith(fence) else (fence or m.group(1))
                continue
            if fence:
                continue
            h = HEADING.match(line)
            if h:
                base = slugify(h.group(2))
                n = seen.get(base, 0)
                out.add(base if n == 0 else f"{base}-{n}")
                seen[base] = n + 1
            out.update(a for a in HTML_ANCHOR.findall(line))
        _anchor_cache[path] = out
    return _anchor_cache[path]


def targets(line: str):
    for rx in (LINK, IMAGE):
        for m in rx.finditer(line):
            yield m.group(1)
    m = REFDEF.match(line)
    if m:
        yield m.group(1)


def check_file(md: Path):
    errors = []
    for lineno, line in strip_code(md.read_text(errors="replace").splitlines()):
        for target in targets(line):
            if SCHEME.match(target):
                continue
            path, _, frag = target.partition("#")
            if path.startswith("/"):
                # an absolute host path (the model pack under /mnt/models, ...): it exists only on the host that wrote
                # the record, so it is not checkable in CI or on another host
                continue
            if path:
                dest = (md.parent / path).resolve()
                try:
                    rel = dest.relative_to(REPO).as_posix()
                except ValueError:
                    rel = None
                if rel in FORTHCOMING:
                    continue
                if not dest.exists():
                    errors.append(f"{md.relative_to(REPO)}:{lineno}: missing target {target}")
                    continue
            else:
                dest = md
            if frag and dest.is_file() and dest.suffix == ".md" and frag not in anchors(dest):
                errors.append(f"{md.relative_to(REPO)}:{lineno}: no anchor #{frag} in {dest.relative_to(REPO)}")
    return errors


def markdown_files():
    for p in sorted(REPO.rglob("*.md")):
        if not SKIP_DIRS.intersection(p.relative_to(REPO).parts):
            yield p


def main(argv):
    files = [Path(a).resolve() for a in argv] or list(markdown_files())
    errors = [e for f in files for e in check_file(f)]
    for e in errors:
        print(e)
    print(f"check_links: {len(files)} files, {len(errors)} broken", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
