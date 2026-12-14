"""The README's no-clone compose.yml ("Run without cloning") runs the same engine settings as deploy/compose.published.yml.

The README block lists only the settings whose production value differs from the engine default. The proof: take
every environment entry of the published file that the README block leaves out, check that its rendered value (nothing
exported, `${VAR:-default}` resolved) is the engine default, and add it back; the result must equal the published
file's rendered environment. The defaults come from:

- tools/configuration.toml (`default` of each [flags.X] entry, written from the read sites; see `canonical_default`);
- the runtime stage of deploy/Dockerfile.source (its ENV lines are set in every container of the image);
- [retired.X] entries (read by nothing);
- EMPTY_IS_UNSET: flags whose read treats an empty value as unset (checked at the read sites named there).

Exceptions to "only what differs": the key, the served model id, and every name in src/prefix.rs
PROMPT_NUMERICS_FLAGS that the published file sets. The prefix tier hashes those flags' raw values into its namespace
(unset and "1" differ), so the README stack and the published file restore each other's prefix snapshots.

Standard library only (CI has no PyYAML; docker is a deny stub in the test sandbox).
"""
import _sandbox  # noqa: F401,I001  (first import: the test sandbox, tests/_sandbox.py)
import re
import sys
import tomllib
import unittest
from pathlib import Path

from test_compose_published import environment, parse

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
from gen_configuration import interpolate  # noqa: E402

README = REPO / "README.md"
PUBLISHED = REPO / "deploy" / "compose.published.yml"
BASE = REPO / "compose.yml"
TOML = REPO / "tools" / "configuration.toml"
DOCKERFILE = REPO / "deploy" / "Dockerfile.source"
PREFIX_RS = REPO / "src" / "prefix.rs"
SECTION = "### Run without cloning"

# Read sites (2026-12-14) where an empty value is unset: api.rs ApiConfig `env()` trims and drops empty values;
# prefix.rs disk_optional compares with "1"; moe.rs expert_stats::path filters empty; env.rs int_opt (empty = None)
# and confidence_policy.rs `!v.is_empty()`.
EMPTY_IS_UNSET = {"WW_DEFAULT_MAX_TOKENS", "WW_PREFIX_DISK_OPTIONAL", "WW_EXPERT_STATS",
                  "WW_BATCH_DRAFT_BUDGET_PER_REQUEST"}
# Always carried, default or not.
REQUIRED = {"LITELLM_MASTER_KEY", "WW_MODEL_ID"}


class _Text:
    """parse() takes a path; this gives it the README block instead."""
    def __init__(self, text):
        self.text = text

    def read_text(self):
        return self.text


def section():
    text = README.read_text()
    start = text.index(SECTION + "\n")
    end = text.index("\n### ", start + len(SECTION))
    return text[start:end]


def blocks(lang):
    return re.findall(rf"^```{lang}\n(.*?)^```$", section(), re.S | re.M)


def rendered(env):
    """The environment Compose passes with nothing exported: defaults taken, entries without a value dropped."""
    out = {}
    for name, value in env.items():
        if value is None:
            continue  # `NAME:` without a value: passed through from the shell only
        out[name] = interpolate(value)
    return out


def canonical_default(text, kind):
    """The value a configuration.toml default stands for, or None when it is not a single value.

    The toml writes defaults as text: `30 s`, `49152 MiB`, `0 (off)`, `on; "0" disables`, `unset (off); only "1"
    enables`, `exact`. The leading token is the value; `unset (X...)` stands for X; for a bool, on = "1", off = "0"
    (every bool reader accepts both); a bare `unset ...` has no single value."""
    if text.startswith("unset ("):
        text = text[len("unset ("):]
    elif text.startswith("unset"):
        return None
    token = re.match(r"[^\s;(),:]+", text)[0]
    if kind == "bool":
        token = {"on": "1", "off": "0"}.get(token, token)
    return token


def is_default(value, text, kind):
    if value == text:
        return True
    token = canonical_default(text, kind)
    if token is None:
        return False
    if value == token:
        return True
    try:
        return float(value) == float(token)
    except ValueError:
        return False


def image_env():
    """ENV of the runtime stage (after the last FROM) of deploy/Dockerfile.source, `${ARG}` values excluded."""
    stage = DOCKERFILE.read_text().rsplit("\nFROM ", 1)[1]
    out = {}
    for m in re.finditer(r"^ENV ((?:.*\\\n)*.*)$", stage, re.M):
        for name, value in re.findall(r"([A-Z_][A-Z0-9_]*)=(\"[^\"]*\"|\S+)", m[1].replace("\\\n", " ")):
            if "$" not in value:
                out[name] = value.strip('"')
    return out


def prompt_numerics():
    body = re.search(r"PROMPT_NUMERICS_FLAGS: &\[&str\] = &\[(.*?)\];", PREFIX_RS.read_text(), re.S)[1]
    return set(re.findall(r'"(WW_[A-Z0-9_]+)"', body))


class ReadmeCompose(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        yaml = blocks("yaml")
        assert len(yaml) == 1, f"{SECTION}: expected one yaml block, found {len(yaml)}"
        cls.block = yaml[0]
        cls.top, cls.svc = parse(_Text(cls.block))
        cls.pub_top, cls.pub = parse(PUBLISHED)
        _, cls.base = parse(BASE)
        cls.env = rendered(environment(cls.svc["environment"]))
        cls.pub_env = rendered(environment(cls.pub["environment"]))
        meta = tomllib.loads(TOML.read_text())
        cls.flags, cls.retired = meta["flags"], meta["retired"]
        cls.image_env = image_env()

    def default_reason(self, name, value):
        """Why leaving `name` out keeps `value` (None = it does not)."""
        if name in self.retired:
            return "retired"
        if value == "":
            return "empty = unset" if name in EMPTY_IS_UNSET else None
        if self.image_env.get(name) == value:
            return "image ENV"
        flag = self.flags.get(name)
        if flag and is_default(value, flag["default"], flag.get("kind")):
            return "engine default"
        return None

    def test_parser_sees_the_block(self):
        self.assertEqual(self.top.get("name"), self.pub_top.get("name"))
        self.assertGreater(len(self.env), 100)
        self.assertIn("LD_LIBRARY_PATH", self.image_env)

    def test_carried_entries_are_copied(self):
        extra = sorted(set(self.env) - set(self.pub_env))
        self.assertEqual(extra, [], "README entries the published file does not set")
        raw, pub_raw = environment(self.svc["environment"]), environment(self.pub["environment"])
        differ = {n: (raw[n], pub_raw[n]) for n in raw if raw[n] != pub_raw[n]}
        self.assertEqual(differ, {}, "README lines differ from the published file's (README, published)")

    def test_environment_equals_published_with_defaults(self):
        applied = dict(self.env)
        missing = {}
        for name, value in self.pub_env.items():
            if name in self.env:
                continue
            if self.default_reason(name, value):
                applied[name] = value
            else:
                missing[name] = value
        self.assertEqual(missing, {}, "published entries that differ from the engine default but the README leaves out")
        self.assertEqual(applied, self.pub_env)

    def test_only_entries_that_differ(self):
        keep = REQUIRED | prompt_numerics()
        redundant = sorted(n for n, v in self.env.items() if n not in keep and self.default_reason(n, v))
        self.assertEqual(redundant, [], "README entries that equal the default (drop them)")
        self.assertLessEqual(REQUIRED, set(self.env))

    def test_prefix_namespace_flags_carried(self):
        set_in_pub = {n for n in prompt_numerics() if self.pub_env.get(n)}
        self.assertEqual(sorted(set_in_pub - set(self.env)), [])

    def test_service_keys(self):
        self.assertEqual(sorted(set(self.pub) - set(self.svc)), ["labels"])
        self.assertEqual(sorted(set(self.svc) - set(self.pub)), [])
        for key in ("image", "container_name", "init", "restart", "stop_grace_period", "user", "runtime",
                    "network_mode", "command", "healthcheck"):
            self.assertEqual(self.svc[key], self.pub[key], key)

    def test_volumes_without_the_cuda_bind(self):
        # compose.yml's paths are relative to the repo root, the layout of the README directory (plans/ beside it);
        # the host-CUDA bind is the one the self-contained image does not need (deploy/bundled-cuda.env).
        expected = [l for l in self.base["volumes"] if "WW_CUDA_DIR" not in l]
        self.assertEqual(len(expected), len(self.base["volumes"]) - 1)
        self.assertEqual(self.svc["volumes"], expected)

    def test_plans_fetched_from_the_ref_the_image_follows(self):
        # The image default is `latest` (moved by every non-prerelease release), so the plan comes from `main`,
        # the ref releases are cut from; a pinned WW_VERSION pairs with the tag in the URL (README says so).
        version = re.search(r"WW_VERSION:-(latest|[\d.]+)\}", self.svc["image"][0])[1]
        self.assertEqual(version, re.search(r"WW_VERSION:-(latest|[\d.]+)\}", self.pub["image"][0])[1])
        shell = "\n".join(blocks("sh"))
        ref = "main" if version == "latest" else "v" + version
        if version == "latest":
            self.assertIn("WW_VERSION=0.1.0", shell)   # the pin example in the .env block
        else:
            self.assertIn(f"\nWW_VERSION={version}\n", shell)
        fetched = set(re.findall(
            rf"curl -fsSL -o (plans/\S+) https://raw\.githubusercontent\.com/theogravity/white-whale/{re.escape(ref)}/(\S+)",
            shell))
        self.assertTrue(fetched)
        self.assertTrue(all(local == remote for local, remote in fetched), fetched)
        needed = {"plans/" + v.split("/plans/", 1)[1] for v in self.env.values() if v.startswith("/plans/")}
        self.assertEqual(needed, {local for local, _ in fetched})
        for path in needed:
            self.assertTrue((REPO / path).is_file(), path)

    def test_env_file_names_the_setup_variables(self):
        shell = "\n".join(blocks("sh"))
        names = set(re.findall(r"^(WW_[A-Z_]+)=", shell, re.M))
        self.assertEqual(names, {"WW_API_KEY", "WW_GPUS", "WW_MODEL_DIR", "WW_HOST_PREFIX_DIR"})
        self.assertRegex(shell, r"(?m)^# Optional: pin a release \(default latest\), e\.g\. WW_VERSION=0\.1\.0")
        self.assertIn("WW_API_KEY=$(openssl rand -hex 32)", shell)

    def test_default_rules(self):
        self.assertEqual(canonical_default("30 s", "int"), "30")
        self.assertEqual(canonical_default('unset (off); only "1" enables', "bool"), "0")
        self.assertEqual(canonical_default('on; "0" disables (other values fail the boot)', "bool"), "1")
        self.assertIsNone(canonical_default("unset", "path"))
        self.assertTrue(is_default("49152", "49152 MiB", "int"))
        self.assertFalse(is_default("6144", "2048 MiB", "int"))
        self.assertFalse(is_default("1", "0 (off)", "bool"))
        self.assertFalse(is_default("/prefix", "unset (no disk prefix tier)", "path"))


if __name__ == "__main__":
    unittest.main()
