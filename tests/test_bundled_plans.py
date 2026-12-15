"""The image bundles the repo's expert placement plans: the final stage of each Dockerfile copies plans/*.json to
/plans, the build context keeps them (the dockerignore files), and docs/setup.md "Bundled plans" lists every one.

A bind mount at /plans (compose.yml, WW_PLANS_DIR) replaces the bundled set; deploy/compose.published.yml mounts
nothing there (tests/test_compose_published.py). Standard library only; docker is a deny stub in the test sandbox.
"""
import _sandbox  # noqa: F401,I001  (first import: the test sandbox, tests/_sandbox.py)
import json
import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PLANS = sorted((REPO / "plans").glob("*.json"))
# Dockerfile -> the dockerignore its build reads (BuildKit: <Dockerfile>.dockerignore beside it, else the root one).
DOCKERFILES = {
    REPO / "deploy" / "Dockerfile.source": REPO / "deploy" / "Dockerfile.source.dockerignore",
    REPO / "Dockerfile": REPO / ".dockerignore",
}
SETUP = REPO / "docs" / "setup.md"


def runtime_copies(dockerfile):
    """(source, destination) of every COPY without --from in the final stage (after the last FROM)."""
    stage = re.split(r"^FROM ", Path(dockerfile).read_text(), flags=re.M)[-1]
    out = []
    for m in re.finditer(r"^COPY (?!--from)(.+)$", stage, re.M):
        *srcs, dest = [w for w in m[1].split() if not w.startswith("--")]
        out += [(s, dest) for s in srcs]
    return out


def _match(pattern, path):
    """Docker's pattern match: `**` any number of path elements, `*` / `?` within one element; a pattern that
    matches a directory also matches everything below it."""
    rx, i = "", 0
    while i < len(pattern):
        if pattern.startswith("**", i):
            rx, i = rx + ".*", i + 2
        else:
            ch = pattern[i]
            rx += "[^/]*" if ch == "*" else "[^/]" if ch == "?" else re.escape(ch)
            i += 1
    return re.fullmatch(rx + "(/.*)?", path) is not None


def ignored(path, patterns):
    """Whether the build context drops `path`: the last matching pattern wins, `!` re-includes."""
    result = False
    for raw in patterns:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        neg = line.startswith("!")
        if _match((line[1:] if neg else line).rstrip("/"), path):
            result = not neg
    return result


class BundledPlans(unittest.TestCase):
    def test_plans_exist_and_parse(self):
        self.assertIn(REPO / "plans" / "cold-planning-1214.json", PLANS)   # the production default since 2026-12-15
        for plan in PLANS:
            json.loads(plan.read_text())
        # Small enough to ship in every image (112 KiB on 2026-12-14).
        self.assertLess(sum(p.stat().st_size for p in PLANS), 4 << 20)

    def test_final_stage_copies_plans(self):
        for dockerfile in DOCKERFILES:
            with self.subTest(dockerfile=dockerfile.name):
                self.assertIn(("plans/*.json", "/plans/"), runtime_copies(dockerfile))

    def test_dockerignore_keeps_the_plans(self):
        for ignore in DOCKERFILES.values():
            patterns = ignore.read_text().splitlines()
            with self.subTest(ignore=ignore.name):
                for plan in PLANS:
                    rel = plan.relative_to(REPO).as_posix()
                    self.assertFalse(ignored(rel, patterns), rel)
                # JSON only, and the whitelist still drops the rest of the tree.
                self.assertTrue(ignored("plans/README.md", patterns))
                self.assertTrue(ignored("benchmarks/results/x.json", patterns))

    def test_ignore_rules(self):
        rules = ["**", "!plans", "plans/**", "!plans/*.json"]
        self.assertFalse(ignored("plans/cold-planning.json", rules))
        self.assertTrue(ignored("plans/notes.txt", rules))
        self.assertTrue(ignored("plans/sub/x.json", rules))
        self.assertTrue(ignored("src/main.rs", rules))
        self.assertFalse(ignored("src/main.rs", rules + ["!src"]))

    def test_setup_lists_every_bundled_plan(self):
        text = SETUP.read_text()
        section = text[text.index("#### Bundled plans\n"):]
        section = section[:section.index("\n#")]
        listed = set(re.findall(r"^\| `([\w.-]+\.json)` \|", section, re.M))
        self.assertEqual(listed, {p.name for p in PLANS}, "docs/setup.md, Bundled plans: table rows vs plans/*.json")


if __name__ == "__main__":
    unittest.main()
