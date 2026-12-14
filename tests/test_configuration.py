"""CONFIGURATION.md is generated (tools/gen_configuration.py from tools/configuration.toml and the code) and
must be current. The Rust side (src/env_registry/tests.rs) checks that every flag, CLI argument and route has
metadata; this test checks the rendered file, the read-site lines and the anchored source references."""
import _sandbox  # noqa: F401,I001  (first import: the test sandbox, tests/_sandbox.py)
import re
import subprocess
import sys
import tomllib
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


class Configuration(unittest.TestCase):
    def test_configuration_md_is_current(self):
        r = subprocess.run([sys.executable, "-I", str(REPO / "tools" / "gen_configuration.py"), "--check"],
                           cwd=REPO, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)


def compose_defaults(path):
    """WW_NAME -> the `${WW_NAME:-default}` default of a compose file's environment block."""
    rx = re.compile(r'^\s+(WW_[A-Z0-9_]+):\s*"?\$\{\1:?-([^}]*)\}"?')
    return {m[1]: m[2] for m in map(rx.match, path.read_text().splitlines()) if m}


class BaseComposeSafety(unittest.TestCase):
    """Ops review M6 (docs/notes/code-review-ops-2026-12-13.md): the base compose.yml is never less safe than the
    engine default. A bool that is off by default (toml) and off in production (the TP2 profile) is not on in base
    compose: WW_TP2_ASYNC_PEER=1 there ran the Xid 31 setting under `ww up --profile base`."""
    EXEMPT = set()  # names allowed on in base only; each needs a reason in its toml note

    def test_no_bool_is_on_in_base_compose_while_off_in_production_and_by_default(self):
        flags = tomllib.loads((REPO / "tools" / "configuration.toml").read_text()).get("flags", {})
        base = compose_defaults(REPO / "compose.yml")
        prod = compose_defaults(REPO / "deploy" / "profiles" / "tp2-prefill.yml")
        bad = []
        for name, b in sorted(base.items()):
            meta = flags.get(name, {})
            if meta.get("kind") != "bool" or name in self.EXEMPT:
                continue
            default = str(meta.get("default", ""))
            off_by_default = re.match(r"(unset|off|0)\b", default) is not None
            if off_by_default and prod.get(name) == "0" and b == "1":
                bad.append(f"{name}: base compose 1, production 0, engine default {default!r}")
        self.assertEqual(bad, [], "\n".join(bad))

    def test_async_peer_is_off_in_base_compose(self):
        self.assertEqual(compose_defaults(REPO / "compose.yml").get("WW_TP2_ASYNC_PEER"), "0")


if __name__ == "__main__":
    unittest.main()
