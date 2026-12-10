"""Reasoning-style plumbing outside app_build: tools/think_styles.py, the quality-probe system wrapper
(benchmarks/harness/quality_system.py) and needles.py's messages (think-style bracket plan)."""
import json
import sys
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "benchmarks" / "harness"))
import think_styles  # noqa: E402  # type: ignore[import-not-found]
import quality_system as qs  # noqa: E402  # type: ignore[import-not-found]


class ThinkStyleTextTests(unittest.TestCase):
    def test_styles(self):
        self.assertEqual(set(think_styles.STYLES), {"none", "terse"})
        self.assertEqual(think_styles.text("none"), "")
        self.assertEqual(think_styles.apply("SYS", "terse"), think_styles.text("terse") + "\n\nSYS")
        self.assertEqual(think_styles.tag("terse"), "~terse")
        with self.assertRaises(KeyError):
            think_styles.text("verbose")


class QualitySystemTests(unittest.TestCase):
    BODY = {"model": "m", "messages": [{"role": "user", "content": "2+2?"}], "temperature": 1, "seed": 7}

    def test_with_system(self):
        data = json.dumps(self.BODY).encode()
        self.assertIs(qs.with_system(data, ""), data)                 # no style: the probe's bytes, unchanged
        self.assertIsNone(qs.with_system(None, "S"))
        self.assertEqual(qs.with_system(b"not json", "S"), b"not json")
        out = json.loads(qs.with_system(data, "S"))
        self.assertEqual(out["messages"], [{"role": "system", "content": "S"}, *self.BODY["messages"]])
        self.assertEqual({k: v for k, v in out.items() if k != "messages"},
                         {k: v for k, v in self.BODY.items() if k != "messages"})
        once = qs.with_system(data, "S")
        self.assertEqual(qs.with_system(once, "S"), once)              # never twice

    def test_install_patches_request(self):
        orig = urllib.request.Request
        try:
            qs.install("S")
            req = urllib.request.Request("http://x/v1/chat/completions", json.dumps(self.BODY).encode(),
                                         {"Content-Type": "application/json"})
            self.assertEqual(json.loads(req.data)["messages"][0], {"role": "system", "content": "S"})
        finally:
            urllib.request.Request = orig


class NeedleMessagesTests(unittest.TestCase):
    def test_plain_unchanged_and_system(self):
        import needles  # type: ignore[import-not-found]
        self.assertEqual(needles.messages("P"), [{"role": "user", "content": "P"}])
        self.assertEqual(needles.messages("P", "S"), [{"role": "system", "content": "S"},
                                                      {"role": "user", "content": "P"}])


if __name__ == "__main__":
    unittest.main()
