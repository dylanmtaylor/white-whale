"""deploy/compose.published.yml runs exactly what production runs: compose.yml + deploy/profiles/tp2-prefill.yml +
deploy/bundled-cuda.env, merged into one file for the published image. Every environment entry, volume and service
key must match, so the sample cannot drift from production (docs/setup.md, "Run the published image").

Allowed differences: the image (ghcr.io/theogravity/white-whale:${WW_VERSION:-...} instead of WW_TP2_IMAGE), no
`build:`, the key without the LITELLM_MASTER_KEY fallback, the bundled-cuda.env values as the CUDA bind's defaults and
relative paths rebased onto deploy/ (Compose resolves them from the compose file's directory), and no plans bind
(the image bundles the plans at /plans; the base file's bind stays as a commented-out override). The comparison parses
the files with the standard library (CI has no PyYAML; docker is a deny stub in the test sandbox).
"""
import _sandbox  # noqa: F401,I001  (first import: the test sandbox, tests/_sandbox.py)
import os
import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BASE = REPO / "compose.yml"
PROFILE = REPO / "deploy" / "profiles" / "tp2-prefill.yml"
BUNDLED = REPO / "deploy" / "bundled-cuda.env"
PUBLISHED = REPO / "deploy" / "compose.published.yml"
IMAGE = re.compile(r"^ghcr\.io/theogravity/white-whale:\$\{WW_VERSION:-(latest|\d+\.\d+\.\d+)\}$")
VAR = re.compile(r"\$\{([A-Z_][A-Z0-9_]*):-((?:[^{}]|\{[^{}]*\})*)\}")


def strip_comment(line):
    """The line without a trailing `  # comment` outside quotes; full-line comments become empty."""
    quote = None
    for i, ch in enumerate(line):
        if quote:
            quote = None if ch == quote else quote
        elif ch in "\"'":
            quote = ch
        elif ch == "#" and (i == 0 or line[i - 1] in " \t"):
            return line[:i].rstrip()
    return line.rstrip()


def parse(path):
    """(top-level keys, service keys) of the white-whale service: {key: [lines below it]}, comments and blank lines
    dropped. The value on the key's own line is the first list item."""
    top, svc, cur, where = {}, {}, None, None
    for raw in path.read_text().splitlines():
        line = strip_comment(raw)
        if not line.strip():
            continue
        m = re.match(r"^([A-Za-z_][\w-]*):\s*(.*)$", line)
        if m:
            top[m[1]] = [m[2]] if m[2] else []
            where, cur = m[1], None
            continue
        m = re.match(r"^    ([A-Za-z_][\w-]*):\s*(.*)$", line)
        if m and where == "services":
            cur = m[1]
            svc[cur] = [m[2]] if m[2] else []
            continue
        if cur is not None and line.startswith("      "):
            svc[cur].append(line[6:])
    return top, svc


def environment(lines):
    """name -> value with surrounding quotes removed (None when empty)."""
    out = {}
    for line in lines:
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*):\s*(.*)$", line)
        assert m, f"not an environment entry: {line!r}"
        v = m[2]
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
            v = v[1:-1]
        out[m[1]] = v or None
    return out


def plans_bind(volumes):
    """The four lines of the long-form bind with `target: /plans` (compose.yml's plans mount)."""
    i = volumes.index("  target: /plans")
    assert volumes[i - 2] == "- type: bind" and volumes[i + 1] == "  read_only: true", volumes[i - 2:i + 2]
    return volumes[i - 2:i + 2]


def without_plans_bind(volumes):
    i = volumes.index("  target: /plans")
    return volumes[:i - 2] + volumes[i + 2:]


def env_file(path):
    return dict(l.split("=", 1) for l in path.read_text().splitlines() if l and not l.startswith("#"))


def rebase(value, overrides):
    """Apply bundled-cuda.env as defaults, then rebase relative defaults from the repo root onto deploy/."""
    def sub(m):
        name, default = m[1], overrides.get(m[1], m[2])
        if default.startswith("./"):
            default = os.path.relpath(REPO / default, REPO / "deploy")
            default = default if default.startswith("../") else "./" + default
        return "${" + name + ":-" + default + "}"
    return VAR.sub(sub, value)


class PublishedCompose(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base_top, cls.base = parse(BASE)
        _, cls.profile = parse(PROFILE)
        cls.top, cls.pub = parse(PUBLISHED)

    def test_parser_sees_the_service(self):
        for svc in (self.base, self.profile, self.pub):
            self.assertIn("environment", svc)
        self.assertGreater(len(environment(self.pub["environment"])), 200)

    def test_image_is_the_published_release(self):
        self.assertEqual(len(self.pub["image"]), 1)
        self.assertRegex(self.pub["image"][0], IMAGE)
        self.assertNotIn("build", self.pub)

    def test_same_service_keys(self):
        expected = (set(self.base) | set(self.profile)) - {"build"}
        self.assertEqual(set(self.pub), expected)
        self.assertEqual(self.top.get("name"), self.base_top.get("name"))

    def test_environment_is_base_plus_profile(self):
        expected = environment(self.base["environment"])
        expected.update(environment(self.profile["environment"]))
        got = environment(self.pub["environment"])
        # The key: production also falls back to a LITELLM_MASTER_KEY in the shell; the sample does not.
        self.assertEqual(expected.pop("LITELLM_MASTER_KEY"), "${WW_API_KEY:-${LITELLM_MASTER_KEY:-}}")
        self.assertEqual(got.pop("LITELLM_MASTER_KEY"), "${WW_API_KEY:-}")
        missing = sorted(set(expected) - set(got))
        extra = sorted(set(got) - set(expected))
        self.assertEqual((missing, extra), ([], []), "environment names differ (missing, extra)")
        differ = {n: (expected[n], got[n]) for n in expected if expected[n] != got[n]}
        self.assertEqual(differ, {}, "environment values differ (production, published)")

    def test_volumes_match_with_bundled_cuda(self):
        # The base volumes with bundled-cuda.env applied, minus the plans bind: the image bundles plans/*.json at
        # /plans (tests/test_bundled_plans.py), so the published file mounts nothing there.
        overrides = env_file(BUNDLED)
        self.assertEqual(set(overrides), {"WW_CUDA_DIR", "WW_HOST_CUDA_TARGET"})
        expected = [rebase(l, overrides) for l in without_plans_bind(self.base["volumes"])]
        self.assertEqual(len(expected), len(self.base["volumes"]) - 4)
        self.assertEqual(self.pub["volumes"], expected)
        self.assertTrue((REPO / "deploy" / "no-host-cuda").is_dir())

    def test_plans_override_is_commented_out(self):
        # The override block: the base file's plans bind, rebased onto deploy/, as comments.
        text = PUBLISHED.read_text()
        bind = [rebase(l, {}) for l in plans_bind(self.base["volumes"])]
        self.assertEqual(bind[1], "  source: ${WW_PLANS_DIR:-../plans}")
        lines = [l.strip() for l in text.splitlines()]
        start = lines.index("# " + bind[0])
        self.assertEqual(lines[start:start + 4], ["# " + l for l in bind])
        self.assertNotIn("target: /plans", "\n".join(strip_comment(l) for l in text.splitlines()))

    def test_other_keys_identical(self):
        for key in sorted(set(self.pub) - {"image", "environment", "volumes"}):
            source = self.profile if key in self.profile else self.base
            self.assertEqual(self.pub[key], source[key], key)

    def test_parser_keeps_quoted_hashes_and_rebases(self):
        self.assertEqual(strip_comment('A: "x # y"  # z'), 'A: "x # y"')
        self.assertEqual(strip_comment("      # only a comment"), "")
        self.assertEqual(rebase("${WW_PLANS_DIR:-./plans}", {}), "${WW_PLANS_DIR:-../plans}")
        self.assertEqual(rebase("${WW_CUDA_DIR:-/usr/local/cuda}", {"WW_CUDA_DIR": "./deploy/no-host-cuda"}),
                         "${WW_CUDA_DIR:-./no-host-cuda}")


if __name__ == "__main__":
    unittest.main()
