"""Exercise the Thelio trial check without contacting an engine."""
import _sandbox  # noqa: F401,I001
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from tools import thelio_smoke


class ThelioSmokeTest(unittest.TestCase):
    def test_fingerprint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_bytes(b"abc")
            (root / "model.safetensors.index.json").write_bytes(b"de")
            data = b"white-whale model pack fingerprint v1" + b"\x03" + bytes(7) + b"abc" + b"\x02" + bytes(7) + b"de"
            self.assertEqual(thelio_smoke.fingerprint(root), hashlib.sha256(data).hexdigest())

    def server(self, answer="42"):
        def request(path, payload=None):
            if path == "/health":
                return {"status": "ok"}
            if path == "/v1/models":
                return {"data": [{"metadata": {"model_pack": {"pack": "1214", "fingerprint": "good"}}}]}
            self.assertEqual(path, "/v1/chat/completions")
            self.assertEqual(payload["temperature"], 0)
            return {"choices": [{"message": {"content": answer}}]}
        return request

    def test_empty_health_then_authenticated_completion(self):
        with patch.object(thelio_smoke.http.client, "HTTPConnection") as connect, \
                patch.object(thelio_smoke, "fingerprint", return_value="good"), \
                patch.dict("os.environ", {"WW_API_KEY": "test-only", "WW_PORT": "8123"}), \
                patch("builtins.print") as output:
            conn = connect.return_value
            response = conn.getresponse.return_value
            response.status = 200
            response.read.side_effect = [
                b"", json.dumps(self.server()("/v1/models")).encode(),
                json.dumps(self.server()("/v1/chat/completions", {"temperature": 0})).encode(),
            ]
            thelio_smoke.main()
            connect.assert_called_with("127.0.0.1", 8123, timeout=120)
            method, path, body, headers = conn.request.call_args.args
            self.assertEqual((method, path), ("POST", "/v1/chat/completions"))
            self.assertEqual(json.loads(body)["temperature"], 0)
            self.assertEqual(headers["Authorization"], "Bearer test-only")
            self.assertNotIn("test-only", str(output.call_args))

    def test_wrong_fingerprint(self):
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            thelio_smoke.check(self.server(), "other")

    def test_wrong_output(self):
        with self.assertRaisesRegex(ValueError, "Expected 42"):
            thelio_smoke.check(self.server("41"), "good")
