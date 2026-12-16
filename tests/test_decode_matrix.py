"""The decode matrix fixture (tools/edit_scaling.py --functions / --distinct / --max-tokens, decode.sh FUNCTIONS= /
DISTINCT=1 / MAX_TOKENS= / PRIME=1) and its tables (benchmarks/harness/analysis/decode_matrix.py), against a local
stub chat server; no engine, no GPU."""
import _sandbox  # noqa: F401,I001  (first import: the test sandbox, tests/_sandbox.py)
import contextlib
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import unittest.mock
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "benchmarks/harness/analysis"))
import decode_matrix  # noqa: E402
import edit_scaling  # noqa: E402

# sha256 of the published 25.6k edit prompt for func_50 (the fixture behind REF25 and the headline 25.6k rows)
PUBLISHED_SHA = "0fd431718937c66f17598069d91890804ec3137dd1d3413b0a9fc70e05200552"


class StubChat(BaseHTTPRequestHandler):
    """Streams a fake edit: a reasoning delta, then `def func_<start>(` and filler content deltas up to max_tokens;
    finish_reason length; usage prompt_tokens = len(prompt) // 4."""
    requests = []
    omit_function = False   # True: the reply never starts the requested function

    def log_message(self, *args):
        pass

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        StubChat.requests.append(body)
        text = body["messages"][0]["content"]
        start = int(re.search(r"Rewrite func_(\d+) through", text).group(1))
        n = body["max_tokens"]
        first = "def other(" if StubChat.omit_function else f"def func_{start}(a: int, b: int) -> int:"
        deltas = [{"reasoning_content": "think"}, {"content": first}]
        deltas += [{"content": " pass"}] * (n - 2)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for d in deltas:   # paced, so concurrent streams overlap as edit_scaling.py requires
            self.wfile.write(b"data: " + json.dumps({"choices": [{"index": 0, "delta": d, "finish_reason": None}]}).encode() + b"\n\n")
            self.wfile.flush()
            time.sleep(0.05)
        self.wfile.write(b"data: " + json.dumps({"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]}).encode() + b"\n\n")
        usage = {"prompt_tokens": len(text) // 4, "completion_tokens": n,
                 "completion_tokens_details": {"reasoning_tokens": 1}}
        self.wfile.write(b"data: " + json.dumps({"choices": [], "usage": usage}).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")


class Stub:
    def __enter__(self):
        StubChat.requests = []
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), StubChat)
        self.base = f"http://127.0.0.1:{self.srv.server_address[1]}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.srv.shutdown()
        self.srv.server_close()


class PromptTests(unittest.TestCase):
    def test_published_fixture_unchanged(self):
        self.assertEqual(hashlib.sha256(edit_scaling.prompt(50).encode()).hexdigest(), PUBLISHED_SHA)
        self.assertEqual([edit_scaling.start_of(i, s) for s in (0, 7, 14) for i in range(6)],
                         [50 + 60 * i + s for s in (0, 7, 14) for i in range(6)])

    def test_distinct_clients_share_no_prefix(self):
        prompts = [edit_scaling.prompt(edit_scaling.start_of(c, 0, 900), 900, c) for c in range(6)]
        for i in range(6):
            for j in range(i + 1, 6):
                common = os.path.commonprefix([prompts[i], prompts[j]])
                self.assertLessEqual(len(common), len("Here is the Python module service_"), (i, j))
        # the same kind of code and the same size: equal lengths up to the requested range's digits
        self.assertLessEqual(max(map(len, prompts)) - min(map(len, prompts)), 4)
        self.assertNotIn("def func_900(", prompts[0])

    def test_requested_functions_exist_in_small_modules(self):
        for functions in (42, 60, 112):
            for c in range(6):
                for shift in (0, 7, 14, 49):
                    s = edit_scaling.start_of(c, shift, functions)
                    self.assertGreaterEqual(s, 0)
                    self.assertLessEqual(s + 40, functions - 1, (functions, c, shift))
                    text = edit_scaling.prompt(s, functions, c)
                    self.assertIn(f"def func_{s}(", text)
                    self.assertIn(f"def func_{s + 40}(", text)


class ClientTests(unittest.TestCase):
    def run_tool(self, argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            edit_scaling.main(argv)
        return [json.loads(line) for line in out.getvalue().splitlines()]

    def test_matrix_options_end_to_end(self):
        with Stub() as stub, unittest.mock.patch.dict(os.environ, {"API_KEY": "test-key"}):
            recs = self.run_tool(["--base", stub.base, "--clients", "3", "--waves", "2", "--vary", "7",
                                  "--functions", "60", "--distinct", "--max-tokens", "5"])
        self.assertEqual([r["wave"] for r in recs], [0, 1])
        self.assertEqual([r["warmup"] for r in recs], [True, False])
        for r in recs:
            self.assertEqual((r["functions"], r["distinct"], r["max_tokens"]), (60, True, 5))
            self.assertEqual([x["client"] for x in r["rows"]], [0, 1, 2])
            self.assertEqual(len({x["prompt_sha256"] for x in r["rows"]}), 3)
            for x in r["rows"]:
                self.assertEqual(x["usage"]["completion_tokens"], 5)
                self.assertGreater(x["client_tok_s"], 0)
        bodies = StubChat.requests
        self.assertEqual(len(bodies), 6)
        self.assertTrue(all(b["max_tokens"] == 5 and b["temperature"] == 0 for b in bodies))

    def test_published_prompt_length_still_enforced(self):
        with Stub() as stub, unittest.mock.patch.dict(os.environ, {"API_KEY": "test-key"}):
            with self.assertRaisesRegex(ValueError, "mismatched prompt length"):
                self.run_tool(["--base", stub.base, "--clients", "1", "--waves", "1", "--max-tokens", "3"])
            # sized or distinct modules only record the length, unless asked to check it
            self.run_tool(["--base", stub.base, "--clients", "1", "--waves", "1", "--max-tokens", "3",
                           "--functions", "50"])
            with self.assertRaisesRegex(ValueError, "mismatched prompt length"):
                self.run_tool(["--base", stub.base, "--clients", "1", "--waves", "1", "--max-tokens", "3",
                               "--functions", "50", "--expect-prompt-tokens", "7"])


    def test_distinct_records_the_function_check(self):
        with Stub() as stub, unittest.mock.patch.dict(os.environ, {"API_KEY": "test-key"}):
            StubChat.omit_function = True
            try:
                recs = self.run_tool(["--base", stub.base, "--clients", "2", "--waves", "1", "--max-tokens", "4",
                                      "--functions", "60", "--distinct"])
                self.assertEqual([x["first_function_present"] for x in recs[0]["rows"]], [False, False])
                with self.assertRaisesRegex(ValueError, "missing requested function"):
                    self.run_tool(["--base", stub.base, "--clients", "1", "--waves", "1", "--max-tokens", "4",
                                   "--functions", "60"])
            finally:
                StubChat.omit_function = False


class DecodeShTests(unittest.TestCase):
    def test_decode_sh_matrix_context(self):
        with tempfile.TemporaryDirectory() as d, Stub() as stub:
            d = Path(d)
            bin_dir = d / "bin"
            bin_dir.mkdir()
            fake = bin_dir / "nvidia-smi"   # vram_sampler's query: a working fake before the deny stub
            fake.write_text("#!/bin/sh\necho '1, 1000'\necho '2, 1000'\n")
            fake.chmod(0o755)
            env = _sandbox.env(WW_BASE=stub.base, WW_BENCH_OUT=str(d / "out"), API_KEY="test-key",
                               SERVER="external", CLIENTS="1 2 3", WAVES="2", VARY="7", FUNCTIONS="60",
                               DISTINCT="1", MAX_TOKENS="4", PRIME="1")
            env["PATH"] = f"{bin_dir}:{env['PATH']}"
            r = subprocess.run(["bash", str(REPO / "benchmarks/harness/decode.sh"), "N1-4k"], env=env,
                               capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            out = d / "out"
            prime = [json.loads(x) for x in (out / "N1-4k-prime.jsonl").read_text().splitlines()]
            self.assertEqual(len(prime), 1)
            self.assertEqual(len(prime[0]["rows"]), 3)   # the largest client count, once
            for c in (1, 2, 3):
                recs = [json.loads(x) for x in (out / f"N1-4k-c{c}.jsonl").read_text().splitlines()]
                self.assertEqual(len(recs), 2)
                self.assertTrue(all(r["distinct"] and r["functions"] == 60 and r["max_tokens"] == 4 for r in recs))
                self.assertEqual(len(recs[1]["rows"]), c)
            # the tables read what decode.sh wrote
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                decode_matrix.main([str(out), "--native", "N1", "--vllm", "N1", "--contexts", "4k",
                                    "--clients", "1,2,3"])
            text = buf.getvalue()
            self.assertIn("| 4k |", text)
            self.assertIn("missing cells: none", text)


class TableTests(unittest.TestCase):
    def write(self, d, name, waves):
        lines = []
        for i, (agg, rates) in enumerate(waves):
            rows = [dict(client=c, usage=dict(prompt_tokens=4131, completion_tokens=1500), client_tok_s=r,
                         began_s=0.0, first_s=0.1 + c * 0.01, end_s=5.0) for c, r in enumerate(rates)]
            lines.append(json.dumps(dict(wave=i, warmup=not i, shared_tok_s=agg, overlap_s=4.0, rows=rows)))
        (d / name).write_text("\n".join(lines) + "\n")

    def test_means_and_delta(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            # warm-up wave 0 is skipped; runs N1 / N2 against V1 / V2
            self.write(d, "N1-4k-c2.jsonl", [(1.0, [1, 1]), (400.0, [200, 190]), (420.0, [210, 200])])
            self.write(d, "N2-4k-c2.jsonl", [(1.0, [1, 1]), (380.0, [190, 180]), (400.0, [200, 190])])
            self.write(d, "V1-4k-c2.jsonl", [(1.0, [1, 1]), (300.0, [150, 140])])
            self.write(d, "V2-4k-c2.jsonl", [(1.0, [1, 1]), (300.0, [150, 140])])
            data = decode_matrix.collect(d, ["N1", "N2", "V1", "V2"], ["4k"], [2])
            self.assertAlmostEqual(data["N1"]["4k"]["cells"][2]["agg"], 410.0)
            self.assertEqual(data["N1"]["4k"]["cells"][2]["waves"], 2)
            self.assertAlmostEqual(data["N1"]["4k"]["cells"][2]["client"], 200.0)
            self.assertAlmostEqual(data["N1"]["4k"]["cells"][2]["client_min"], 195.0)
            a = decode_matrix.mean_of(data, ["N1", "N2"], "4k", 2, "agg")
            b = decode_matrix.mean_of(data, ["V1", "V2"], "4k", 2, "agg")
            self.assertAlmostEqual(a, 400.0)
            self.assertAlmostEqual(decode_matrix.delta(a, b), 100.0 / 3)
            table = decode_matrix.headline(data, ["N1", "N2"], ["V1", "V2"], ["4k"], [2], {"4k": "4.1k"})
            self.assertIn("| 4.1k | 400 / 300 |", table)
            rows = decode_matrix.full(data, ["N1", "N2"], ["V1", "V2"], ["4k"], [2], "agg", {})
            self.assertIn("| 4k | 2 | 410.0 / 390.0 | **400.0** | 300.0 / 300.0 | **300.0** | +33.3 % |", rows)

    def test_missing_cell_is_reported(self):
        with tempfile.TemporaryDirectory() as d:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                decode_matrix.main([d, "--native", "N1", "--vllm", "V1", "--contexts", "4k", "--clients", "1"])
            self.assertIn("missing cells: ['N1-4k-c1', 'V1-4k-c1']", buf.getvalue())
            self.assertIn("n/a / n/a", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
