"""Replay tests/fixtures/api/ through the official openai / anthropic SDK parsers (tools/api_conformance.py).
Skipped when the SDKs are not importable; run them with
`uv run --no-project --with openai --with anthropic python tools/api_conformance.py`."""
import _sandbox  # noqa: F401,I001  (first import: the test sandbox, tests/_sandbox.py)
import contextlib
import importlib.util
import io
import json
import shutil
import subprocess
import sys
import tempfile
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

    def no_tool_fixtures(self) -> Path:
        """The fixtures with the chat and Anthropic answers rewritten to plain text (no tool call), as a live model
        may answer."""
        d = Path(tempfile.mkdtemp(prefix="api-no-tool-"))
        for f in (REPO / "tests" / "fixtures" / "api").iterdir():
            shutil.copy(f, d / f.name)
        chat = json.loads((d / "openai_chat.json").read_text())
        chat["choices"][0]["message"].pop("tool_calls")
        chat["choices"][0]["finish_reason"] = "stop"
        (d / "openai_chat.json").write_text(json.dumps(chat))
        msg = json.loads((d / "anthropic.json").read_text())
        msg["content"] = [b for b in msg["content"] if b["type"] != "tool_use"]
        msg["stop_reason"] = "end_turn"
        (d / "anthropic.json").write_text(json.dumps(msg))
        self.addCleanup(shutil.rmtree, d)
        return d

    def run_tool(self, *args):
        return subprocess.run([sys.executable, str(REPO / "tools" / "api_conformance.py"), *args],
                              capture_output=True, text=True, timeout=300)

    def test_answer_without_tool_call_is_skipped_live_not_failed(self):
        d = self.no_tool_fixtures()
        r = self.run_tool("--fixtures", str(d), "--shapes-only")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("skip  chat tool call: skipped: model did not call a tool", r.stdout)
        self.assertIn("skip  messages tool_use: skipped: model did not call a tool", r.stdout)
        self.assertIn("0 failed, 3 tool check(s) skipped", r.stdout)
        # the scripted replay still insists on the tool call
        strict = self.run_tool("--fixtures", str(d))
        self.assertEqual(strict.returncode, 1, strict.stdout)
        self.assertIn("FAIL  openai chat: AssertionError: chat tool call: no tool call", strict.stdout)

    def test_check_is_lazy(self):
        sys.path.insert(0, str(REPO / "tools"))
        import api_conformance as ac  # type: ignore[import-not-found]
        live, fixtures = ac.Check(live=True), ac.Check(live=False)
        live.scripted(lambda: [][0], "never evaluated live")
        with self.assertRaisesRegex(AssertionError, "x: IndexError"):
            fixtures.scripted(lambda: [][0], "x")
        with contextlib.redirect_stdout(io.StringIO()):
            live.tool(lambda: None, lambda c: True, "absent")
        self.assertEqual(live.skipped, ["absent"])
        with self.assertRaisesRegex(AssertionError, "shape"):
            live.tool(lambda: {"name": "other"}, lambda c: c["name"] == "get_weather", "present")
        live.tool(lambda: {"a": 1}, lambda c: True, "exact ignored live", exact=lambda c: False)
        with self.assertRaises(AssertionError):
            fixtures.tool(lambda: {"a": 1}, lambda c: True, "exact", exact=lambda c: False)


if __name__ == "__main__":
    unittest.main()
