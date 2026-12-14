"""Reasoning-style plumbing outside app_build: tools/think_styles.py, the quality-probe system wrapper
(benchmarks/harness/quality_system.py) and needles.py's messages (think-style bracket plan)."""
import _sandbox  # noqa: F401,I001  (first import: the test sandbox, tests/_sandbox.py)
import io
import json
import sys
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch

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


class SingleSourceTests(unittest.TestCase):
    """One copy of each instruction: tools/think_styles/<style>.txt, read by the tool and compiled into the engine
    (src/think_style.rs include_str!, WW_THINK_STYLE / think_style)."""

    def test_text_is_the_shared_file(self):
        file = (ROOT / "tools" / "think_styles" / "terse.txt").read_text(encoding="utf-8")
        self.assertEqual(think_styles.text("terse"), file.rstrip("\n"))
        self.assertTrue(think_styles.text("terse").startswith("Reasoning style: "))
        engine = (ROOT / "src" / "think_style.rs").read_text(encoding="utf-8")
        self.assertIn('include_str!("../tools/think_styles/terse.txt")', engine)
        tool = (ROOT / "tools" / "think_styles.py").read_text(encoding="utf-8")
        self.assertNotIn(think_styles.text("terse")[:40], tool, "no second copy in the tool")
        self.assertNotIn(think_styles.text("terse")[:40], engine, "no second copy in the engine")

    def test_api_md_quotes_the_text_verbatim(self):
        api = (ROOT / "API.md").read_text(encoding="utf-8")
        self.assertIn("> " + think_styles.text("terse") + "\n", api)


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

    def test_explicit_style_field(self):
        data = json.dumps(self.BODY).encode()
        out = json.loads(qs.with_system(data, "", "none"))        # style none: plain messages, explicit field
        self.assertEqual(out["messages"], self.BODY["messages"])
        self.assertEqual(out["think_style"], "none")
        once = qs.with_system(data, "S", "terse")
        self.assertEqual(json.loads(once)["think_style"], "terse")
        self.assertEqual(qs.with_system(once, "S", "terse"), once)     # idempotent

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
    def test_ask_names_the_style(self):
        import needles  # type: ignore[import-not-found]
        sent = []

        class Resp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def fake(req, timeout=None):
            sent.append(json.loads(req.data))
            return Resp(json.dumps({"choices": [{"message": {"content": "x"}}]}).encode())

        with patch.object(needles, "urlopen", fake):
            needles.ask("http://x", "k", "P")
            needles.ask("http://x", "k", "P", 10, "S", "terse")
        self.assertEqual([b["think_style"] for b in sent], ["none", "terse"])

    def test_plain_unchanged_and_system(self):
        import needles  # type: ignore[import-not-found]
        self.assertEqual(needles.messages("P"), [{"role": "user", "content": "P"}])
        self.assertEqual(needles.messages("P", "S"), [{"role": "system", "content": "S"},
                                                      {"role": "user", "content": "P"}])


if __name__ == "__main__":
    unittest.main()
