"""Replay tests/fixtures/api/ through the official openai / anthropic SDK parsers (tools/api_conformance.py).
Skipped when the SDKs are not importable; run them with
`uv run --no-project --with openai --with anthropic python tools/api_conformance.py`."""
import importlib.util
import subprocess
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


@unittest.skipUnless(importlib.util.find_spec("openai") and importlib.util.find_spec("anthropic"),
                     "needs the openai and anthropic SDKs: uv run --no-project --with openai --with anthropic "
                     "python tools/api_conformance.py")
class SdkFixtures(unittest.TestCase):
    def test_fixtures_parse_with_the_official_sdks(self):
        r = subprocess.run([sys.executable, str(REPO / "tools" / "api_conformance.py")],
                           capture_output=True, text=True, timeout=300)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("0 failed", r.stdout)


if __name__ == "__main__":
    unittest.main()
