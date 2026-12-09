"""CONFIGURATION.md is generated (tools/gen_configuration.py from tools/configuration.toml and the code) and
must be current. The Rust side (src/env_registry/tests.rs) checks that every flag, CLI argument and route has
metadata; this test checks the rendered file, the read-site lines and the anchored source references."""
import subprocess
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


class Configuration(unittest.TestCase):
    def test_configuration_md_is_current(self):
        r = subprocess.run([sys.executable, "-I", str(REPO / "tools" / "gen_configuration.py"), "--check"],
                           cwd=REPO, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)


if __name__ == "__main__":
    unittest.main()
