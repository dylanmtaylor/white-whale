"""App-building fixture (tools/app_build.py) against an in-process fake OpenAI server, and its `app` phase in
benchmarks/harness/warm_bracket.py (phase summary, report columns, mock session). CPU only."""
import _sandbox  # noqa: F401,I001  (first import: the test sandbox, tests/_sandbox.py)
import argparse
import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from email.message import Message
from unittest.mock import patch
from urllib.error import HTTPError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "benchmarks" / "harness"))
import app_build as ab  # noqa: E402  # type: ignore[import-not-found]
import warm_bracket as wb  # noqa: E402  # type: ignore[import-not-found]
import app_history as ah  # noqa: E402  # type: ignore[import-not-found]

KEY = "fake-key-not-a-secret"
FROZEN_40K = "7b5c81a6f94bab7d56d0076aa7380ac248e914590ed1000a7b278d3a081e7b07"  # app_history v1, seed 20261209


def stamp(t):
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f") + "123Z"


class FakeServer:
    """Scripted chat completions: after a user turn the model thinks and calls write_file and run; after tool
    results it answers in text. /metrics counts batch steps (2 tokens per step) like the engine's JSON."""

    def __init__(self, log_path=None, require_key=True, probe=False):
        self.bodies, self.lock, self.log, self.idle_after = [], threading.Lock(), log_path, 0
        self.m: dict[str, Any] = dict(batch_steps=0, requests_started=0, prefix_reused_tokens=0,
                                      idle_tool_prefill_tokens=0)
        if probe:  # WW_SPEC_PROBE=1 engine: per request 4 gated (1 top-1, 1 runner-up, 3 top-4) and 6 drafted steps
            self.m["spec_probe"] = {k: 0 for k in ab.PROBE_KEYS} | {k: [0] * 10 for k in ab.PROBE_LISTS}
        srv = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def authed(self):
                return not require_key or self.headers.get("Authorization") == f"Bearer {KEY}"

            def do_GET(self):
                if not self.authed():
                    return self.send_error(401)
                if self.path == "/metrics":
                    with srv.lock:
                        if srv.idle_after:
                            srv.idle_after -= 1
                            srv.m["idle_tool_prefill_tokens"] += 100 * (srv.idle_after == 0)
                        body = json.dumps(srv.m).encode()
                elif self.path == "/v1/models":
                    body = b'{"data": []}'
                else:
                    return self.send_error(404)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                if not self.authed():
                    return self.send_error(401)
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with srv.lock:
                    srv.bodies.append(body)
                n = len(body["messages"])
                if srv.log:
                    with open(srv.log, "a") as f:
                        f.write(f"{stamp(time.time())} prefix tier=ram tokens={90 * n}\n")
                last = body["messages"][-1]["role"]
                if last == "user":
                    thinking = ["Let", " me", " plan", f" step {n}."]
                    content = []
                    calls = [{"index": 0, "id": f"srv-{time.time_ns()}", "type": "function",
                              "function": {"name": "write_file", "arguments": '{"path": "a.txt", '}},
                             {"index": 0, "function": {"arguments": '"content": "hi"}'}},
                             {"index": 1, "id": f"srv-{time.time_ns()}", "type": "function",
                              "function": {"name": "run", "arguments": {"command": "pytest -q"}}}]
                    finish = "tool_calls"
                else:
                    thinking, content, calls, finish = ["Ok."], ["Done", " with", f" {n}."], [], "stop"
                tokens = len(thinking) + len(content) + 2 * bool(calls)
                frames = [{"role": "assistant", "content": ""}] + [{"reasoning_content": t} for t in thinking] \
                    + [{"content": c} for c in content] + ([{"tool_calls": calls}] if calls else [])
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for d in frames:
                    chunk = {"id": "chatcmpl-x", "choices": [{"index": 0, "delta": d, "finish_reason": None}]}
                    self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
                    self.wfile.flush()
                    time.sleep(0.002)
                self.wfile.write(b"data: " + json.dumps({"choices": [{"index": 0, "delta": {},
                                                                       "finish_reason": finish}]}).encode() + b"\n\n")
                usage = {"prompt_tokens": 100 * n, "completion_tokens": tokens,
                         "completion_tokens_details": {"reasoning_tokens": len(thinking)},
                         "prompt_tokens_details": {"cached_tokens": 90 * n}}
                self.wfile.write(b"data: " + json.dumps({"choices": [], "usage": usage}).encode() + b"\n\n")
                self.wfile.write(b"data: [DONE]\n\n")
                with srv.lock:
                    srv.m["batch_steps"] += (tokens + 1) // 2
                    srv.m["requests_started"] += 1
                    # idle prefill after a tool-call response: visible from the second /metrics sample on (the
                    # client's post-request sample, then the next request's pre-request sample)
                    srv.idle_after = 2 if calls else 0
                    sp = srv.m.get("spec_probe")
                    if sp:
                        for k, v in dict(steps_gated=4, gated_top1_hit=1, gated_top2_hit=1, gated_top4_hit=3,
                                         steps_drafted=6, drafted_proposed=30, drafted_accepted=12,
                                         gated_time_ms=61.0, drafted_time_ms=90.0, probe_ms=1.0,
                                         committed_prob_sum=1.2).items():
                            sp[k] += v
                        sp["confidence_hist"][2] += 4
                        sp["confidence_top1_hit"][2] += 1
                    if srv.log:
                        with open(srv.log, "a") as f:
                            f.write(f"{stamp(time.time())} speculative source=learned rounds={tokens // 2} "
                                    f"proposed={tokens} accepted={tokens // 2}\n")

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def sse(*events, done=True):
    lines = [(b"data: " + json.dumps(e).encode(), float(i)) for i, e in enumerate(events)]
    return lines + ([(b"data: [DONE]", float(len(events)))] if done else [])


class StreamTests(unittest.TestCase):
    def test_parse_reasoning_content_split_tool_calls_and_usage(self):
        out = ab.read_stream(sse(
            {"choices": [{"delta": {"role": "assistant", "content": ""}}]},
            {"choices": [{"delta": {"reasoning_content": "Think"}}]},
            {"choices": [{"delta": {"reasoning": " more"}}]},
            {"choices": [{"delta": {"content": "Hello"}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "s1", "function": {"name": "run",
                                                                                         "arguments": '{"comm'}}]}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": 'and": "ls"}'}}]},
                          "finish_reason": "tool_calls"}]},
            {"choices": [], "usage": {"completion_tokens": 7, "completion_tokens_details": {"reasoning_tokens": 3}}}))
        self.assertEqual(out["reasoning"], "Think more")
        self.assertEqual(out["content"], "Hello")
        self.assertEqual(out["calls"], [{"name": "run", "arguments": '{"command": "ls"}', "id": "s1"}])
        self.assertEqual((out["finish"], out["done"], out["reasoning_deltas"], out["content_deltas"]),
                         ("tool_calls", True, 2, 1))
        self.assertEqual((out["first"], out["last"], out["reasoning_end"]), (1.0, 5.0, 2.0))
        r = ab.row(dict(out, began=0.5, end=6.0))
        self.assertEqual((r["output_tokens"], r["reasoning_tokens"], r["reasoning_source"]), (7, 3, "usage"))
        self.assertEqual((r["ttft_s"], r["decode_s"], r["decode_tok_s"]), (0.5, 4.0, 1.5))

    def test_errors_and_tokenizer_fallback(self):
        with self.assertRaisesRegex(RuntimeError, "stream error"):
            ab.read_stream(sse({"error": {"message": "boom"}}))
        self.assertFalse(ab.read_stream(sse({"choices": []}, done=False))["done"])
        out = ab.read_stream(sse({"choices": [{"delta": {"reasoning_content": "a b c"}}]},
                                 {"choices": [], "usage": {"completion_tokens": 4}}))
        with patch.object(ab, "COUNT_TOKENS", lambda text: len(text.split())):
            r = ab.row(dict(out, began=0.0, end=1.0))
        self.assertEqual((r["reasoning_tokens"], r["reasoning_source"]), (3, "tokenizer"))
        self.assertIsNone(ab.row(dict(out, began=0.0, end=1.0))["reasoning_tokens"])

    def test_digest_ignores_server_ids_and_timing(self):
        a = dict(reasoning="r", content="c", calls=[{"name": "run", "arguments": "{}", "id": "x1"}], first=1.0)
        b = dict(a, calls=[{"name": "run", "arguments": "{}", "id": "x2"}], first=9.0)
        self.assertEqual(ab.output_digest([a]), ab.output_digest([b]))
        self.assertNotEqual(ab.output_digest([a]), ab.output_digest([dict(a, content="c ")]))
        self.assertNotEqual(ab.output_digest([a]), ab.output_digest([dict(a, reasoning="", content="rc")]))
        self.assertEqual(len(ab.output_digest([])), 64)


class CannedToolTests(unittest.TestCase):
    def test_results(self):
        t = ab.TASK_BY_ID["fastapi-todo"]
        self.assertEqual(ab.tool_result(t, 0, "write_file", {"path": "a.py", "content": "xyz"}, 0),
                         "ok: wrote 3 bytes to a.py")
        self.assertEqual(ab.tool_result(t, 0, "write_file", None, 0), "error: missing path")
        self.assertIn("Successfully installed", ab.tool_result(t, 0, "run", {"command": "pip install -r r.txt"}, 0))
        self.assertIn("1 failed", ab.tool_result(t, 1, "run", {"command": "pytest -q"}, 0))
        self.assertIn("16 passed", ab.tool_result(t, 1, "run", {"command": "pytest -q"}, 1))
        self.assertIn("16 passed", ab.tool_result(t, 3, "run", {"command": "pytest -q"}, 0))
        self.assertEqual(ab.tool_result(t, 0, "run", {"command": "ls"}, 0), "")
        self.assertIn("no such file", ab.tool_result(t, 0, "read_file", {"path": "x"}, 0))
        self.assertIn("unknown tool", ab.tool_result(t, 0, "web", {}, 0))

    def test_task_set(self):
        self.assertEqual(len(ab.TASKS), 5)
        self.assertEqual(len(set(ab.TASK_IDS)), 5)
        for t in ab.TASKS:
            self.assertTrue(3 <= len(t["turns"]) <= 4, t["id"])
            self.assertTrue(t["tests"] and t["install"])
        v = ab.variant(ab.TASKS[0], 1)
        self.assertEqual(ab.job_name(dict(task=v["id"], project=v["project"])), "threejs-configurator@configurator-2")
        self.assertEqual(ab.job_name(dict(task="rust-cli", project="ledger-cli")), "rust-cli")


class SeedTests(unittest.TestCase):
    def test_seed_base_is_fixed_per_request_and_absent_by_default(self):
        from types import SimpleNamespace as NS
        task = dict(project="p1")
        self.assertIsNone(ab.request_seed(NS(), task, 0, 0))
        self.assertIsNone(ab.request_seed(NS(seed_base=None), task, 0, 0))
        a = ab.request_seed(NS(seed_base=7), task, 1, 2)
        self.assertEqual(a, ab.request_seed(NS(seed_base=7), dict(project="p1"), 1, 2))
        self.assertNotEqual(a, ab.request_seed(NS(seed_base=7), task, 1, 3))
        self.assertNotEqual(a, ab.request_seed(NS(seed_base=7), dict(project="p2"), 1, 2))
        self.assertTrue(0 <= a < 2**31)


class LogTests(unittest.TestCase):
    def test_spec_lines_and_attribution(self):
        log = "\n".join([f"{stamp(10.0)} speculative source=learned rounds=10 proposed=14 accepted=12",
                         f"{stamp(11.0)} speculative source=lookup rounds=2 proposed=40 accepted=30",
                         f"{stamp(20.5)} speculative source=learned rounds=5 proposed=5 accepted=1",
                         f"{stamp(99.0)} speculative source=learned rounds=7 proposed=7 accepted=7",
                         "speculative source=learned rounds=1 proposed=1 accepted=1",
                         f"{stamp(12.0)} step-timing steps=256 sessions=2.00"])
        lines = ab.spec_lines(log)
        self.assertEqual(len(lines), 5)
        self.assertAlmostEqual(lines[0][0], 10.0, places=3)
        self.assertIsNone(lines[4][0])
        recs: list[dict[str, Any]] = [dict(t0=9.0, t1=12.0), dict(t0=20.0, t1=21.0)]
        tot = ab.attribute(recs, log)
        self.assertEqual(recs[0]["spec"]["learned"], dict(rounds=10, proposed=14, accepted=12, requests=1))
        self.assertEqual(recs[0]["spec"]["lookup"]["accepted"], 30)
        self.assertEqual((recs[0]["accepted_per_step"], recs[0]["proposed_per_step"]), (3.5, 4.5))
        self.assertEqual((recs[1]["accepted_per_step"], recs[1]["proposed_per_step"]), (0.2, 1.0))
        # session: both windows plus the untimestamped line; the line at 99 s is after the last window
        self.assertEqual(tot["learned"]["rounds"], 16)
        self.assertEqual(ab.per_step({"learned": dict(rounds=0, proposed=0, accepted=0)}), (None, None))

    def test_metrics_delta(self):
        self.assertEqual(ab.metrics_delta(dict(batch_steps=5, requests_started=1, prefix_reused_tokens=7, x=1),
                                          dict(batch_steps=9, requests_started=3, prefix_reused_tokens=7, x=9)),
                         dict(batch_steps=4, requests_started=2, prefix_reused_tokens=0))
        self.assertIsNone(ab.metrics_delta(None, {"batch_steps": 1}))
        self.assertIsNone(ab.metrics_delta({"batch_steps": 1}, {}))   # no /metrics sample counts as unavailable
        self.assertEqual(ab.metrics_delta({"batch_steps": 1}, {"other": 2}), {})


class TreeTests(unittest.TestCase):
    """WW_TREE_LOWCONF counters (`/metrics` spec_tree): deltas, flat form, sums, rates and the warm-bracket lines."""
    def sample(self, **kw):
        return {"batch_steps": 1, "spec_tree": {k: 0 for k in ab.TREE_KEYS} | kw}

    def test_deltas_flat_sum_and_rates(self):
        a = self.sample(fired=10, root_hit_c1=2, skipped_parity=4)
        b = self.sample(fired=30, root_hit_c1=6, root_hit_c2=8, root_hit_later=2, child_hit=3, tokens_committed_extra=19,
                        rows_extra=40, skipped_parity=14, skipped_other=6, draft_ms=4.0)
        d = ab.tree_delta(a, b)
        assert d is not None
        self.assertEqual((d["fired"], d["root_hit_c1"], d["skipped_parity"]), (20, 4, 10))
        self.assertIsNone(ab.tree_delta({"batch_steps": 1}, b))          # tree never on: no block
        self.assertEqual(ab.tree_from_flat(wb.flatten(b)), b["spec_tree"])
        self.assertIsNone(ab.tree_from_flat({"batch_steps": 2}))
        tot = ab.tree_add([d, None, d])
        assert tot is not None
        self.assertEqual((tot["fired"], tot["tokens_committed_extra"]), (40, 38))
        self.assertIsNone(ab.tree_add([None]))
        r = ab.tree_rates(d, output_tokens=190)
        assert r is not None
        self.assertEqual((r["fired"], r["gated"], r["fired_share"]), (20, 36, round(20 / 36, 4)))
        self.assertEqual((r["c1"], r["c2"], r["later"], r["hit"], r["child"]), (0.2, 0.4, 0.1, 0.7, 0.15))
        self.assertEqual((r["extra_per_fired"], r["rows_per_fired"], r["draft_ms_per_fired"]), (0.95, 2.0, 0.2))
        self.assertEqual(r["extra_share"], 0.1)
        self.assertIsNone(ab.tree_rates(self.sample()["spec_tree"]))      # no gated round
        only_skips = ab.tree_rates(dict(self.sample(skipped_other=3)["spec_tree"]))
        assert only_skips is not None
        self.assertEqual((only_skips["fired"], only_skips["hit"], only_skips["extra_share"]), (0, None, None))

    def test_bracket_lines(self):
        d = ab.tree_delta(self.sample(), self.sample(fired=4, root_hit_c1=1, root_hit_c2=2, tokens_committed_extra=3,
                                                     rows_extra=8, skipped_parity=4, draft_ms=1.0))
        app = {"tree_rates": ab.tree_rates(d, 30), "tree_tasks": {"rust-cli": ab.tree_rates(d, 30)}}
        lines = wb.tree_lines({"name": "T21", "phases": {"app": app}})
        self.assertEqual(len(lines), 3)
        self.assertTrue(lines[0].startswith("spec tree T21"))
        self.assertIn("fired 4/8 gated rounds (50.0%", lines[1])
        self.assertIn("c1=25.0% c2=50.0%", lines[1])
        self.assertIn("+0.750 tokens and 2.000 rows per tree round (10.0% of the output)", lines[1])
        self.assertEqual(wb.tree_lines({"name": "C", "phases": {"app": {}}}), [])
        # The app phase picks the tree block from the phase's flat /metrics delta.
        flat = {f"spec_tree.{k}": v for k, v in (d or {}).items()}
        s = wb.app_phase([], "", None, flat)
        self.assertEqual(s["tree"]["fired"], 4)
        self.assertEqual(s["tree_rates"]["c2"], 0.5)


class ProbeTests(unittest.TestCase):
    def sample(self, **kw):
        sp = {k: 0 for k in ab.PROBE_KEYS} | {k: [0] * 10 for k in ab.PROBE_LISTS}
        for k, v in kw.items():
            sp[k] = v
        return {"batch_steps": 1, "spec_probe": sp}

    def test_deltas_flat_and_sum(self):
        a = self.sample(steps_gated=10, gated_top1_hit=2, confidence_hist=[1] * 10)
        b = self.sample(steps_gated=25, gated_top1_hit=5, gated_time_ms=7.5, confidence_hist=[1, 4] + [1] * 8)
        d = ab.probe_delta(a, b)
        assert d is not None
        self.assertEqual((d["steps_gated"], d["gated_top1_hit"], d["gated_time_ms"]), (15, 3, 7.5))
        self.assertEqual(d["confidence_hist"], [0, 3] + [0] * 8)
        self.assertIsNone(ab.probe_delta({"batch_steps": 1}, b))      # probe off: no block
        self.assertIsNone(ab.probe_delta(None, b))
        flat = wb.flatten(b)
        self.assertEqual(ab.probe_from_flat(flat), b["spec_probe"])
        self.assertIsNone(ab.probe_from_flat({"batch_steps": 3}))
        tot = ab.probe_add([d, None, d])
        assert tot is not None
        self.assertEqual((tot["steps_gated"], tot["confidence_hist"][1]), (30, 6))
        self.assertIsNone(ab.probe_add([None]))

    def test_rates_and_tree_model(self):
        # the note's worked example: p 0.25, q 0.5, S 15 ms, r 0.75 ms -> shape (2) step gain +47.7 %
        self.assertAlmostEqual(ab.tree_gain(0.25, 0.5, 1.0, 15.0, 0.75), 1.625 * 15 / 16.5 - 1)
        self.assertAlmostEqual(ab.tree_gain(0.25, 0.5, 0.5, 15.0, 0.75), 1 / (0.5 + 0.5 / (1.625 * 15 / 16.5)) - 1)
        d = dict(steps_gated=100, gated_top1_hit=20, gated_top2_hit=40, gated_top4_hit=75, steps_drafted=50,
                 steps_other=50, gated_time_ms=1520.0, probe_ms=20.0, drafted_time_ms=1500.0, other_time_ms=0.0,
                 drafted_accepted=100, committed_prob_sum=30.0)
        r = ab.probe_rates(d)
        assert r is not None
        self.assertEqual((r["p"], r["q"], r["top4"], r["gated_step_share"]), (0.2, 0.5, 0.75, 0.5))
        self.assertEqual((r["gated_time_share"], r["gated_step_ms"], r["probe_ms_per_gated"]), (0.5, 15.0, 0.2))
        self.assertEqual((r["committed_prob_mean"], r["drafted_accepted_per_step"]), (0.3, 2.0))
        self.assertAlmostEqual(r["tree2_gain"]["0.75"], round(ab.tree_gain(0.2, 0.5, 0.5, 15.0, 0.75), 4))
        self.assertTrue(r["go"])
        # all top-1 hits: no q, no model
        r = ab.probe_rates(dict(d, gated_top1_hit=100))
        assert r is not None
        self.assertIsNone(r["q"])
        self.assertNotIn("tree2_gain", r)
        self.assertIsNone(ab.probe_rates(None))
        self.assertIsNone(ab.probe_rates({k: 0 for k in ab.PROBE_KEYS}))
        low = ab.probe_rates(dict(d, gated_top1_hit=5, gated_top2_hit=5, gated_time_ms=170.0, probe_ms=20.0))
        assert low is not None
        self.assertFalse(low["go"])


class DriverTests(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp(prefix="app-build-test-"))
        self.log = self.d / "engine.log"
        self.srv = FakeServer(self.log)
        self.env = patch.dict(os.environ, {"WW_API_KEY": KEY, "WW_MODEL_ID": "test-model"})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.srv.close()

    def run_main(self, *extra):
        buf, self.stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(self.stderr):
            rc = ab.main(["--base", self.srv.base, "--model", "test-model", "--tasks", "fastapi-todo,rust-cli",
                          "--log-file", str(self.log), "--tokenizer", str(self.d / "none.json"), *ab.SHORT_ARGS,
                          *extra])
        self.assertEqual(rc, 0)
        lines = [json.loads(l) for l in buf.getvalue().splitlines()]
        self.assertTrue(lines[-1]["summary"])
        # task records in completion order (clients interleave), then the log record, then the summary
        tasks = sorted((r for r in ab.fold_log(lines) if "sha256" in r and "task" in r),
                       key=lambda r: (r["client"], lines.index(next(x for x in lines if x.get("task") == r["task"]
                                                                       and x.get("project") == r["project"]))))
        return tasks + [lines[-1]]

    def test_end_to_end_records_summary_and_replay(self):
        recs = self.run_main("--transcripts", str(self.d / "tr"))
        tasks, summary = recs[:-1], recs[-1]
        self.assertEqual([r["task"] for r in tasks], ["fastapi-todo", "rust-cli"])
        fa = tasks[0]
        # 4 turns x (tool call round + answer) = 8 requests; 3 turns for rust-cli
        self.assertEqual((fa["requests"], fa["turns"], tasks[1]["requests"]), (8, 4, 6))
        self.assertEqual(fa["output_tokens"], 4 * (4 + 2) + 4 * (1 + 3))
        self.assertEqual(fa["reasoning_tokens"], 4 * 4 + 4 * 1)
        self.assertAlmostEqual(fa["thinking_share"], 20 / 40)
        self.assertEqual(fa["tool_calls"], 8)
        self.assertEqual(fa["metrics_delta"]["requests_started"], 8)
        self.assertEqual(fa["tokens_per_step"], round(40 / fa["metrics_delta"]["batch_steps"], 3))
        self.assertEqual(fa["spec"]["learned"]["requests"], 8)
        self.assertIsNotNone(fa["accepted_per_step"])
        self.assertTrue(fa["t0"] < fa["t1"] <= tasks[1]["t0"])
        self.assertTrue(all(len(r["sha256"]) == 64 for r in tasks))
        self.assertEqual(summary["summary"], True)
        self.assertEqual(summary["tasks"], ["fastapi-todo", "rust-cli"])
        self.assertEqual(summary["hashes"], {"fastapi-todo": fa["sha256"], "rust-cli": tasks[1]["sha256"]})
        self.assertEqual(summary["output_tokens"], fa["output_tokens"] + tasks[1]["output_tokens"])
        self.assertEqual(summary["spec"]["learned"]["requests"], 14)
        for k in ("decode_tok_s", "thinking_share", "tokens_per_step", "accepted_per_step", "proposed_per_step",
                  "wall_tok_s", "sha256", "version"):
            self.assertIsNotNone(summary[k], k)
        # requests: greedy, tools sent, history replayed with the driver's own call ids and reasoning
        b = self.srv.bodies
        self.assertTrue(all(x["temperature"] == 0 and x["stream"] and len(x["tools"]) == 3 for x in b))
        self.assertEqual(b[0]["model"], "test-model")
        second = b[1]["messages"]
        self.assertEqual(second[2]["tool_calls"][0]["id"], "call_fastapi-todo_0_0_0")
        self.assertEqual(second[2]["tool_calls"][0]["function"]["arguments"], '{"path": "a.txt", "content": "hi"}')
        self.assertEqual(second[2]["reasoning_content"], "Let me plan step 2.")
        self.assertEqual([m["role"] for m in second], ["system", "user", "assistant", "tool", "tool"])
        self.assertEqual(second[3]["content"], "ok: wrote 2 bytes to a.txt")
        self.assertIn("1 failed", second[4]["content"])
        self.assertIn("/work/todo-api", second[0]["content"])
        tr = json.loads((self.d / "tr" / "todo-api.json").read_text())
        self.assertEqual(tr["task"], "fastapi-todo")
        # a rerun reproduces every hash and every prompt byte (server ids differ)
        first_prompts = [json.dumps(x["messages"]) for x in b]
        again = self.run_main()
        self.assertEqual([r["sha256"] for r in again[:-1]], [r["sha256"] for r in tasks])
        self.assertEqual([json.dumps(x["messages"]) for x in self.srv.bodies[len(first_prompts):]], first_prompts)

    def test_probe_counters_per_task_and_summary(self):
        self.assertNotIn("probe", self.run_main()[0])                   # engine without the probe: no fields
        self.srv.close()
        self.srv = FakeServer(self.log, probe=True)
        recs = self.run_main()
        tasks, summary = recs[:-1], recs[-1]
        fa = tasks[0]
        self.assertEqual((fa["probe"]["steps_gated"], fa["probe"]["confidence_hist"][2]), (32, 32))
        self.assertEqual((fa["probe_rates"]["p"], fa["probe_rates"]["q"]), (0.25, round(1 / 3, 4)))
        self.assertEqual(summary["probe"]["steps_gated"], 4 * 14)
        self.assertEqual(summary["probe_rates"]["gated_step_share"], 0.4)
        self.assertEqual(summary["probe_rates"]["gated_time_share"], 0.4)
        self.assertEqual(summary["probe_rates"]["gated_step_ms"], 15.0)
        # warm bracket app phase: the phase /metrics delta overall, the task records per task, report lines
        flat = {f"spec_probe.{k}": v for k, v in wb.flatten(summary["probe"]).items()}
        s = wb.phase_summary("app", tasks, wb.metrics_delta({}, {"spec_probe": summary["probe"]}) or flat, "", 0, 1)
        self.assertEqual(s["probe"]["steps_gated"], 56)
        self.assertEqual(s["probe_rates"]["p"], 0.25)
        self.assertEqual(set(s["probe_tasks"]), {"fastapi-todo", "rust-cli"})
        lines = wb.probe_lines({"name": "P", "phases": {"app": s}})
        self.assertEqual(len(lines), 4)
        self.assertIn("p=0.250 q=0.333", lines[1])
        self.assertIn("40.0% of decode time", lines[1])
        self.assertIn("tree (2) phase gain", lines[1])
        self.assertEqual(wb.probe_lines({"name": "C", "phases": {"app": {}}}), [])

    def test_requests_per_turn_cap_and_client_aggregation(self):
        recs = self.run_main("--requests-per-turn", "1", "--clients", "3")
        tasks, summary = recs[:-1], recs[-1]
        # every client runs every task, order rotated per client, project variants for clients 1 and 2
        self.assertEqual([ab.job_name(r) for r in tasks],
                         ["fastapi-todo", "rust-cli", "rust-cli@ledger-cli-2", "fastapi-todo@todo-api-2",
                          "fastapi-todo@todo-api-3", "rust-cli@ledger-cli-3"])
        self.assertEqual([r["client"] for r in tasks], [0, 0, 1, 1, 2, 2])
        self.assertEqual(tasks[0]["requests"], 4)
        self.assertNotIn("spec", tasks[0])          # concurrent sessions: session totals only
        self.assertNotIn("metrics_delta", tasks[0])
        self.assertNotIn("thinking_steps", tasks[0]["rows"][0])   # no /metrics boundary samples at C > 1
        self.assertIsNone(summary["decode_tok_s"])
        self.assertEqual(summary["clients"], 3)
        self.assertIn("fastapi-todo@todo-api-2", summary["hashes"])
        per = summary["clients_summary"]
        self.assertEqual([c["client"] for c in per], [0, 1, 2])
        self.assertEqual(per[1]["tasks"], ["rust-cli@ledger-cli-2", "fastapi-todo@todo-api-2"])
        self.assertEqual(sum(c["output_tokens"] for c in per), summary["output_tokens"])
        self.assertEqual(per[0]["output_tokens"], tasks[0]["output_tokens"] + tasks[1]["output_tokens"])
        self.assertEqual(summary["aggregate_tok_s"], summary["wall_tok_s"])   # session tokens / wall, not a rate sum
        self.assertTrue(all(c["decode_tok_s"] for c in per))
        self.assertEqual(summary["segments"]["requests"], sum(r["requests"] for r in tasks))

    def test_solo_client_is_that_clients_workload_alone(self):
        multi = self.run_main("--requests-per-turn", "1", "--clients", "3")
        want = {ab.job_name(r): r["sha256"] for r in multi[:-1] if r["client"] == 2}
        solo = self.run_main("--requests-per-turn", "1", "--solo-client", "2")
        tasks, summary = solo[:-1], solo[-1]
        self.assertEqual([ab.job_name(r) for r in tasks], ["fastapi-todo@todo-api-3", "rust-cli@ledger-cli-3"])
        self.assertEqual({r["client"] for r in tasks}, {2})
        self.assertEqual(summary["hashes"], want)
        self.assertEqual(summary["settings"]["solo_client"], 2)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            ab.main(["--base", self.srv.base, "--clients", "2", "--solo-client", "1"])

    def test_argument_errors(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            ab.main(["--base", self.srv.base, "--tasks", "nope"])


class WarmBracketAppTests(unittest.TestCase):
    def records(self, shas, t0=100.0):
        out = []
        for i, (name, sha) in enumerate(shas.items()):
            rows = [dict(output_tokens=101, decode_s=1.0)]
            out.append(dict(task=name, project=ab.TASK_BY_ID[name]["project"], requests=1, output_tokens=101,
                            reasoning_tokens=50, decode_s=1.0, sha256=sha, t0=t0 + 10 * i, t1=t0 + 10 * i + 5,
                            metrics_delta=dict(batch_steps=50), rows=rows))
        return out

    def test_phase_summary_identity_and_metrics(self):
        ref = {"rust-cli": "a" * 64, "fastapi-todo": "b" * 64}
        recs = self.records(ref)
        log = f"{stamp(101.0)} speculative source=learned rounds=40 proposed=60 accepted=52\n" \
              f"{stamp(111.0)} speculative source=learned rounds=60 proposed=40 accepted=28\n"
        s = wb.phase_summary("app", recs + [ab.summary(recs, 1)], {"batch_steps": 100}, log, 100.0, 120.0, ref=ref)
        self.assertTrue(s["hashes"]["ok"])
        self.assertEqual((s["hashes"]["good"], s["hashes"]["total"], s["hashes"]["reference"]), (2, 2, "prime-app"))
        self.assertEqual(s["tok_s"], 100.0)
        self.assertEqual(s["accepted_per_step"], 0.8)
        self.assertEqual(s["proposed_per_step"], 1.0)
        self.assertAlmostEqual(s["thinking_share"], 100 / 202, places=4)
        self.assertEqual(s["tokens_per_step"], 2.02)
        self.assertEqual(s["tasks"]["rust-cli"]["accepted_per_step"], 1.3)
        bad = wb.phase_summary("app", self.records({"rust-cli": "c" * 64}), {}, "", 0, 1, ref=ref)
        self.assertFalse(bad["hashes"]["ok"])
        self.assertEqual(bad["hashes"]["first_diff"], "rust-cli")
        missing = wb.phase_summary("app", self.records({"rust-cli": "a" * 64}), {}, "", 0, 1, ref=ref)
        self.assertEqual(missing["hashes"]["first_diff"], "fastapi-todo")
        self.assertFalse(wb.phase_summary("app", [], {}, "", 0, 1, ref=None)["hashes"]["ok"])
        m = wb.arm_metrics({"phases": {"app": s}})
        self.assertEqual((m["app_tok_s"], m["app_accepted_per_step"]), (100.0, 0.8))

    def test_plan_tool_cmd_and_dry_run(self):
        plan = wb.parse_plan(["C", "X:WW_A=1", "C"], "c1,app")
        self.assertEqual(plan["phases"], ["c1", "app"])
        self.assertEqual(wb.tool_cmd("app", "http://h:1", "tools"),
                         ["python3", "app_build.py", "--clients", "1", "--base", "http://h:1"])
        a = type("A", (), dict(base="http://h:1", image="img", out="/tmp/o", prime="warm", prefix_dir="/p",
                               session_env="", compose=""))()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            wb.dry_run(plan, a)
        self.assertIn("prime-app", buf.getvalue())
        self.assertIn("app_build.py", buf.getvalue())
        self.assertIn("app phase: per-task output hashes", buf.getvalue())

    def test_mock_session_with_app_phase(self):
        sys.path.insert(0, str(ROOT / "tests"))
        from test_warm_bracket import MockEngine
        d = Path(tempfile.mkdtemp(prefix="app-wb-"))
        eng = MockEngine(d)
        try:
            o = d / "s"
            o.mkdir()
            (o / "plan.json").write_text(json.dumps(wb.parse_plan(
                ["C", "X1:WW_MOCK_SPEED=0.9", "X2:WW_MOCK_BREAK_HASH=1", "C"], "c1,app")))
            with patch.object(wb, "drain", lambda e, **k: None), contextlib.redirect_stdout(io.StringIO()), \
                    patch.dict(os.environ, {"API_KEY": "mock-key-not-a-secret"}):
                rc = wb.main(["run", "--backend", "mock", "--plan", str(o / "plan.json"), "--out", str(o),
                              "--base", eng.base, "--log-file", eng.log, "--prefix-dir", str(d / "prefix")])
        finally:
            eng.close()
        self.assertEqual(rc, 0, (o / "runner.log").read_text())
        meta = json.loads((o / "session.json").read_text())
        self.assertEqual(len(meta["prime_result"]["prime-app"]["hashes"]), 5)
        arms = wb.jsonl(o / "arms.jsonl")
        app = [a["phases"]["app"] for a in arms]
        self.assertTrue(app[0]["hashes"]["ok"] and app[1]["hashes"]["ok"] and app[3]["hashes"]["ok"])
        self.assertFalse(app[2]["hashes"]["ok"])
        self.assertEqual(app[2]["hashes"]["first_diff"], "threejs-configurator")
        self.assertEqual(app[0]["accepted_per_step"], 1.3)
        self.assertEqual(app[0]["proposed_per_step"], 1.4)
        self.assertGreater(app[1]["tok_s"], app[0]["tok_s"])
        text, summary = wb.report(o, gate=False)
        self.assertIn("app t/s", text)
        self.assertIn("app a/st", text)
        self.assertEqual(summary["verdicts"]["X1"]["metrics"]["app_tok_s"]["beats_both"], True)
        self.assertEqual(summary["verdicts"]["X2"]["verdict"], "invalid")


def real_counter():
    """The checkpoint tokenizer as encode(text) -> count, or None (no `tokenizers` module or no checkpoint)."""
    try:
        from tokenizers import Tokenizer  # type: ignore[import-not-found]
        import ww_env  # type: ignore[import-not-found]
        tok = Tokenizer.from_file(ww_env.model_file("tokenizer.json"))
    except Exception:
        return None
    return lambda text: len(tok.encode(text, add_special_tokens=False).ids) if text else 0


class HistoryTests(unittest.TestCase):
    def test_deterministic_and_well_formed(self):
        a, b = ah.generate(12000, 7), ah.generate(12000, 7)
        self.assertEqual(json.dumps(a), json.dumps(b))                 # same seed -> same bytes
        self.assertNotEqual(ah.digest(a), ah.digest(ah.generate(12000, 8)))
        self.assertNotEqual(ah.digest(a), ah.digest(ah.generate(13000, 7)))
        self.assertEqual(ah.generate(0), [])
        self.assertEqual(a[0]["role"], "user")
        self.assertEqual(a[-1]["role"], "assistant")
        self.assertNotIn("tool_calls", a[-1])
        open_ids: list[str] = []
        for m in a:   # every tool call is answered right after its assistant message, ids unique
            if m["role"] == "tool":
                self.assertEqual(m["tool_call_id"], open_ids.pop(0))
            else:
                self.assertEqual(open_ids, [], m["role"])
                open_ids = [c["id"] for c in m.get("tool_calls") or []]
                for c in m.get("tool_calls") or []:
                    json.loads(c["function"]["arguments"])
        ids = [c["id"] for m in a for c in m.get("tool_calls") or []]
        self.assertEqual(len(ids), len(set(ids)))
        for n in (5000, 40000):     # the proxy lands within 1 % of N
            self.assertLess(abs(ah.size(ah.generate(n)) - n), 0.01 * n)

    def test_frozen_bytes(self):
        # the default history's bytes are part of the fixture: a change re-baselines every app hash
        self.assertEqual(ah.digest(ah.generate(40000)), FROZEN_40K)

    def test_real_token_count_within_2_percent(self):
        enc = real_counter()
        if enc is None:
            self.skipTest("needs the `tokenizers` module and the checkpoint tokenizer "
                          "(uv run --with tokenizers==0.22.2 python -m unittest tests.test_app_build)")
        for n, seed in ((10000, 1), (40000, ah.DEFAULT_SEED), (40000, 9), (80000, 4)):
            got = ah.count_tokens(ah.generate(n, seed), enc)
            self.assertLess(abs(got - n), 0.02 * n, (n, seed, got))


class GridTests(unittest.TestCase):
    """tools/app_build.py's copy of src/model.rs `checkpoints()` (power-of-two chunk multiples below the last point,
    then last_compute, then last_prefix; PREFIX_BLOCK_TOKENS 64, chunk 12288)."""

    def test_checkpoints_match_the_rust_tests(self):
        # src/model.rs pin_targets_take_last_compute_and_the_final_checkpoint
        self.assertEqual(ab.checkpoints(404_000)[-2:], [393_216, 403_968])
        self.assertEqual(ab.checkpoints(404_000)[:6], [12288, 24576, 49152, 98304, 196608, 393216])
        self.assertEqual(ab.checkpoints(24_577)[-1], 24_576)
        self.assertEqual(ab.checkpoints(4793), [4736])
        self.assertEqual(ab.checkpoints(0), [])
        self.assertEqual(ab.checkpoints(64), [])
        self.assertEqual(ab.checkpoints(65), [64])

    def test_grid_cases(self):
        self.assertEqual((ab.checkpoints(10_000), ab.pow2_point(10_000)), ([9984], 0))
        self.assertEqual((ab.checkpoints(30_000), ab.pow2_point(30_000)), ([12288, 24576, 29952], 24576))
        self.assertEqual((ab.checkpoints(50_000), ab.pow2_point(50_000)), ([12288, 24576, 49152, 49984], 49152))
        self.assertEqual(ab.pow2_point(45_000), 24576)            # 36864 = 3 x chunk is last_compute, not 2^k
        # an agent's next turn restores the old last_compute while it stays in the same chunk ...
        self.assertEqual(ab.predicted_restore(31_000, [(30_000, 30_000)]), 24576)
        self.assertEqual(ab.predicted_restore(40_000, [(30_000, 30_000)]), 24576)
        self.assertEqual(ab.predicted_restore(52_000, [(50_000, 50_000)]), 49152)
        self.assertEqual(ab.predicted_restore(60_000, [(50_000, 50_000), (52_000, 52_000)]), 49152)
        # ... and only the shared part of another task's prompt counts (system + history ~41k)
        self.assertEqual(ab.predicted_restore(50_000, [(45_000, 41_000)]), 24576)
        self.assertEqual(ab.predicted_restore(10_000, [(9_000, 9_000)]), 0)
        self.assertEqual(ab.predicted_restore(30_000, []), 0)
        self.assertEqual((ab.prefill_steps(0, 30_000), ab.prefill_steps(24_576, 31_000), ab.prefill_steps(5, 5)),
                         (4, 2, 0))
        self.assertIn("restored at 24576 of 31000", ab.grid_label(dict(restored=24576, prompt_tokens=31000, grid=2,
                                                                       pow2_point=24576, predicted_restore=24576)))


class SegmentTests(unittest.TestCase):
    def out(self, **kw):
        base = dict(reasoning="r", content="c", calls=[], first=1.0, last=5.0, reasoning_end=3.0, visible_first=3.2,
                    reasoning_deltas=1, content_deltas=1, finish="stop", began=0.5, end=5.5,
                    usage={"prompt_tokens": 31000, "completion_tokens": 301,
                           "prompt_tokens_details": {"cached_tokens": 24576},
                           "completion_tokens_details": {"reasoning_tokens": 201}},
                    m0={"batch_steps": 1000}, visible_mark={"batch_steps": 1102}, m1={"batch_steps": 1152})
        base.update(kw)
        return base

    def test_row_segments(self):
        r = ab.row(self.out())
        self.assertEqual((r["restored"], r["thinking_tokens"], r["visible_tokens"]), (24576, 201, 100))
        self.assertEqual((r["ttft_s"], r["ttfv_s"], r["thinking_s"], r["visible_s"]), (0.5, 2.7, 2.0, 2.0))
        self.assertEqual((r["thinking_tok_s"], r["visible_tok_s"]), (100.0, 50.0))
        # 2 prompt steps (24576 -> 29952 -> 31000) come out of the thinking segment
        self.assertEqual((r["prefill_steps"], r["thinking_steps"], r["visible_steps"]), (2, 100, 50))
        no_think = ab.row(self.out(reasoning="", reasoning_end=None, visible_first=1.0, visible_mark=None,
                                   usage={"prompt_tokens": 100, "completion_tokens": 51,
                                          "completion_tokens_details": {"reasoning_tokens": 0}}))
        self.assertEqual((no_think["thinking_s"], no_think["visible_s"], no_think["visible_tok_s"]), (0.0, 4.0, 12.5))
        self.assertEqual((no_think["restored"], no_think["visible_steps"]), (None, 150))   # 2 prompt steps (64-token checkpoint)
        self.assertNotIn("batch_steps", ab.row(self.out(m0=None)))
        # Anthropic / DeepSeek usage names for the restored prefix
        self.assertEqual(ab.restored_tokens({"cache_read_input_tokens": 7}), 7)
        self.assertEqual(ab.restored_tokens({"prompt_cache_hit_tokens": 5}), 5)

    def test_summary_shares_and_per_segment_steps(self):
        rows = [dict(ab.row(self.out()), turn=0, request=0, tool_s=1.0),
                dict(ab.row(self.out()), turn=1, request=0, tool_s=0.0)]
        seg = ab.segment_summary(rows)
        self.assertEqual((seg["wall_s"], seg["prefill_s"], seg["decode_s"], seg["tool_s"]), (11.0, 1.0, 8.0, 1.0))
        # the rest of the wall is the stream tail after the last token (usage frame, close): other_s
        self.assertEqual(seg["other_s"], 1.0)
        self.assertAlmostEqual(seg["prefill_share"] + seg["decode_share"] + seg["tool_share"] + 1 / 11, 1.0, places=3)
        self.assertEqual((seg["thinking_share"], seg["thinking_tok_s"], seg["visible_tok_s"]), (round(402 / 602, 4),
                                                                                                100.5, 50.0))
        self.assertEqual((seg["thinking_tokens_per_step"], seg["thinking_accepted_per_step"]), (2.01, 1.01))
        self.assertEqual((seg["visible_tokens_per_step"], seg["visible_accepted_per_step"]), (2.0, 1.0))
        self.assertEqual((seg["restored_tokens"], seg["computed_prompt_tokens"]), (2 * 24576, 2 * (31000 - 24576)))
        turns = ab.turn_summaries(rows)
        self.assertEqual([t["turn"] for t in turns], [0, 1])
        self.assertEqual(turns[0]["wall_s"], 6.0)
        probe = {"steps_drafted": 10, "drafted_accepted": 15}
        seg = ab.segment_summary([dict(rows[0], thinking_probe=probe, visible_probe=dict(probe, drafted_accepted=5))])
        self.assertEqual((seg["thinking_drafted_accepted_per_step"], seg["visible_drafted_accepted_per_step"]),
                         (1.5, 0.5))


class LongRegimeDriverTests(unittest.TestCase):
    srv: FakeServer
    d: Path
    log: Path
    stderr: io.StringIO
    setUp, tearDown, run_main = DriverTests.setUp, DriverTests.tearDown, DriverTests.run_main

    def test_user_delay_and_resend_modes(self):
        """Closed loop (session N, promoted): --user-delay sleeps before every user turn after a session's first;
        --resend shapes the re-sent reasoning (Codex drops it, omp's deepseek route sends an empty one as " ")."""
        self.assertEqual(ab.resent_reasoning("Plan."), {"reasoning_content": "Plan."})
        self.assertEqual(ab.resent_reasoning(""), {})
        self.assertEqual(ab.resent_reasoning("Plan.", "drop-reasoning"), {})
        self.assertEqual(ab.resent_reasoning("", "space-reasoning"), {"reasoning_content": " "})
        self.assertEqual(ab.resent_reasoning("Plan.", "space-reasoning"), {"reasoning_content": "Plan."})
        slept: list[float] = []
        with patch.object(ab, "SLEEP", lambda s: slept.append(s)):
            recs = self.run_main("--user-delay", "1.5", "--resend", "drop-reasoning", "--tasks", "fastapi-todo")
        turns = recs[0]["turns"]
        # the tool delay is 0 under SHORT_ARGS: every sleep is a user think time, one per user turn but the first
        self.assertEqual(slept, [1.5] * (turns - 1))
        sent = [m for b in self.srv.bodies for m in b["messages"] if m["role"] == "assistant"]
        self.assertTrue(sent and all("reasoning_content" not in m for m in sent))
        self.assertEqual((recs[-1]["settings"]["user_delay"], recs[-1]["settings"]["resend"]), (1.5, "drop-reasoning"))
        plain = self.run_main("--tasks", "fastapi-todo")
        self.assertNotIn("user_delay", plain[-1]["settings"])
        self.assertNotIn("resend", plain[-1]["settings"])

    def test_drop_reasoning_drops_the_history_reasoning_too(self):
        """Round 4: a Codex-like client never sends a reasoning, the frozen history included (else the engine's prompt
        proof would credit it from the history); exact and space-reasoning clients send the history unchanged."""
        hist = ah.generate(3000)
        self.assertTrue(any(m.get("reasoning_content") for m in hist))
        self.assertIs(ab.resent_history(hist, "exact"), hist)
        self.assertIs(ab.resent_history(hist, "space-reasoning"), hist)
        dropped = ab.resent_history(hist, "drop-reasoning")
        self.assertFalse(any("reasoning_content" in m for m in dropped))
        self.assertEqual([{k: v for k, v in m.items() if k != "reasoning_content"} for m in hist], dropped)
        self.assertTrue(any(m.get("reasoning_content") for m in hist), "the generated history is not modified")
        with patch.object(ab, "SLEEP", lambda s: None):
            self.run_main("--history", "3000", "--resend", "drop-reasoning", "--tasks", "fastapi-todo")
        sent = [m for b in self.srv.bodies for m in b["messages"] if m["role"] == "assistant"]
        self.assertTrue(sent and all("reasoning_content" not in m for m in sent))
        self.srv.bodies.clear()
        with patch.object(ab, "SLEEP", lambda s: None):
            self.run_main("--history", "3000", "--tasks", "fastapi-todo")
        first = self.srv.bodies[0]["messages"]
        self.assertTrue(any(m.get("reasoning_content") for m in first if m["role"] == "assistant"))

    def test_resend_modes_per_client(self):
        """Review r3 M4: a comma list gives client c the c-th re-send mode (the last repeats); --solo-client K takes
        the K-th, so a mixed run's mismatching client can run alone with its own mode."""
        self.assertEqual([ab.client_resend("exact,drop-reasoning", c) for c in range(3)],
                         ["exact", "drop-reasoning", "drop-reasoning"])
        self.assertEqual(ab.client_resend("space-reasoning", 4), "space-reasoning")
        self.assertEqual(ab.resend_arg("exact,drop-reasoning"), "exact,drop-reasoning")
        with self.assertRaises(argparse.ArgumentTypeError):
            ab.resend_arg("exact,codex")
        with patch.object(ab, "SLEEP", lambda s: None):
            self.run_main("--solo-client", "1", "--resend", "exact,drop-reasoning", "--tasks", "fastapi-todo")
        sent = [m for b in self.srv.bodies for m in b["messages"] if m["role"] == "assistant"]
        self.assertTrue(sent and all("reasoning_content" not in m for m in sent))

    def test_history_effort_tool_delay_and_prefix_lines(self):
        slept: list[float] = []
        with patch.object(ab, "SLEEP", lambda s: slept.append(s)):
            recs = self.run_main("--history", "3000", "--tool-delay", "0.25", "--effort", "low", "--thinking", "off",
                                 "--requests-per-turn", "2", "--tasks", "fastapi-todo,rust-cli")
        tasks, summary = recs[:-1], recs[-1]
        b = self.srv.bodies
        hist = ah.generate(3000)
        first = b[0]["messages"]
        self.assertIn("/work/projects", first[0]["content"])
        self.assertEqual(first[1:1 + len(hist)], hist)
        self.assertTrue(first[1 + len(hist)]["content"].startswith("Next task, a new project in /work/projects/todo-api."))
        # the second task starts from the same system + history prefix
        second_task = b[tasks[0]["requests"]]["messages"]
        self.assertEqual(second_task[:1 + len(hist)], first[:1 + len(hist)])
        self.assertIn("/work/projects/ledger-cli", second_task[1 + len(hist)]["content"])
        self.assertTrue(all(x["reasoning_effort"] == "low" and x["thinking"] == {"type": "disabled"} for x in b))
        # one sleep per tool call (write_file + run per tool round), recorded as tool_s
        calls = sum(len(r["tool_calls"]) for t in tasks for r in t["rows"])
        self.assertEqual(slept, [0.25] * calls)
        r0 = tasks[0]["rows"][0]
        self.assertEqual(r0["tool_calls"], ["write_file", "run"])
        self.assertFalse(r0["idle_eligible"])            # 8 output tokens < 512
        self.assertEqual(r0["idle_prefill_tokens"], 100)  # /metrics idle_tool_prefill_tokens between the requests
        self.assertEqual(tasks[0]["metrics_delta"]["idle_tool_prefill_tokens"], 400)
        # engine restore lines attached per request, grid fields present
        n0 = len(first)
        self.assertEqual(r0["prefix_line"], {"tier": "ram", "tokens": 90 * n0})
        self.assertEqual((r0["grid"], r0["predicted_restore"]), (100 * n0 // ab.CHUNK, 0))
        self.assertEqual(r0["restored"], 90 * n0)
        self.assertIn("thinking_steps", r0)
        self.assertIn("turns_summary", tasks[0])
        self.assertEqual(summary["settings"]["history"], 3000)
        self.assertEqual(summary["settings"]["effort"], "low")
        # rerun: same prompts (history frozen), same hashes
        n_first = len(b)
        again = self.run_main("--history", "3000", "--tasks", "fastapi-todo,rust-cli", "--requests-per-turn", "2",
                              "--effort", "low", "--thinking", "off")
        self.assertEqual([r["sha256"] for r in again[:-1]], [r["sha256"] for r in tasks])
        self.assertEqual(json.dumps(self.srv.bodies[n_first]["messages"]), json.dumps(first))

    def test_effort_values_and_idle_eligibility(self):
        ns = type("A", (), dict(thinking="on", effort="60"))()
        self.assertEqual(ab.request_extra(ns), {"thinking": {"type": "enabled"}, "reasoning_effort": 60})
        self.assertEqual(ab.request_extra(type("A", (), dict(thinking="on", effort=None))()),
                         {"thinking": {"type": "enabled"}})
        for bad in ("101", "huge", "0"):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                ab.main(["--base", self.srv.base, "--effort", bad])
        # a 40k history with a delay above 200 ms is above the default idle cap: the tool says so
        with patch.object(ab, "SLEEP", lambda s: None):
            self.run_main("--history", "40000", "--tool-delay", "0.5", "--tasks", "rust-cli", "--requests-per-turn", "1")
        self.assertIn("WW_IDLE_TOOL_PREFILL_MAX_TOKENS", self.stderr.getvalue())

    def test_defaults_are_the_long_regime(self):
        ap_defaults: dict[str, Any] = {}
        real = ab.argparse.ArgumentParser.parse_args

        def grab(self_, argv=None, namespace=None):
            ns = real(self_, argv, namespace)
            ap_defaults.update(vars(ns))
            raise SystemExit(0)
        with patch.object(ab.argparse.ArgumentParser, "parse_args", grab), self.assertRaises(SystemExit):
            ab.main([])
        self.assertEqual((ap_defaults["history"], ap_defaults["max_tokens"], ap_defaults["requests_per_turn"],
                          ap_defaults["tool_delay"], ap_defaults["thinking"], ap_defaults["effort"]),
                         (40000, 8192, 4, 0.5, "on", None))


class AppShortPhaseTests(unittest.TestCase):
    def test_phase_commands(self):
        self.assertEqual(wb.tool_cmd("app-short", "http://h:1", "tools"),
                         ["python3", "app_build.py", "--clients", "1", *ab.SHORT_ARGS, "--base", "http://h:1"])
        self.assertEqual(wb.tool_cmd("prime-app-short", "http://h:1", "tools")[4:-2], ab.SHORT_ARGS)
        plan = wb.parse_plan(["C", "X:WW_A=1", "C"], "c1,app,app-short")
        a = type("A", (), dict(base="http://h:1", image="img", out="/tmp/o", prime="warm", prefix_dir="/p",
                               session_env="", compose=""))()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            wb.dry_run(plan, a)
        self.assertIn("prime-app-short", buf.getvalue())
        self.assertIn("app-short phase: per-task output hashes == the prime-app-short pass", buf.getvalue())


class ReviewFixTests(unittest.TestCase):
    setUp, tearDown, run_main = DriverTests.setUp, DriverTests.tearDown, DriverTests.run_main
    srv: FakeServer
    d: Path
    log: Path
    stderr: io.StringIO

    def raw(self, *extra, rc=0):
        buf, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
            got = ab.main(["--base", self.srv.base, "--model", "test-model", "--tasks", "fastapi-todo,rust-cli",
                           "--tokenizer", str(self.d / "none.json"), *ab.SHORT_ARGS, *extra])
        self.assertEqual(got, rc, err.getvalue())
        return [json.loads(l) for l in buf.getvalue().splitlines()], err.getvalue()

    def test_require_probe_fails_loudly_without_counters(self):
        out, err = self.raw("--require-probe", rc=2)
        self.assertEqual(out, [])
        self.assertIn("engine has no spec_probe counters", err)
        self.assertEqual(self.srv.bodies, [])                    # nothing sent
        self.srv.close()
        self.srv = FakeServer(self.log, probe=True)
        out, _ = self.raw("--require-probe", "--tasks", "rust-cli")
        self.assertIn("probe", out[0])

    def test_log_command_failure_is_reported_not_parsed(self):
        out, err = self.raw("--log-cmd", "sh -c 'echo prefix tier=ram tokens=99 >&2; echo no such container >&2; exit 1'")
        self.assertIn("log command exited 1", err)
        logrec = [r for r in out if r.get("log")][0]
        self.assertIn("no such container", logrec["error"])
        self.assertIn("log command exited 1", out[-1]["log_error"])
        self.assertNotIn("spec", out[-1])
        self.assertTrue(all("prefix_line" not in x for r in out if "rows" in r for x in r["rows"]))
        out, err = self.raw("--log-file", str(self.d / "missing.log"))
        self.assertIn("log file", out[-1]["log_error"])

    def test_regime_label(self):
        first = [dict(rows=[dict(restored=0, predicted_restore=0), dict(restored=24576, predicted_restore=24576)])]
        rep = [dict(rows=[dict(restored=49152, predicted_restore=0), dict(restored=24576, predicted_restore=24576)])]
        self.assertEqual(ab.regime(first)["kind"], "first-pass")
        r = ab.regime(rep)
        self.assertEqual((r["kind"], r["restored_beyond_prediction"]), ("repeat", 1))
        self.assertIn("not the real-session regime", r["label"])
        self.assertEqual(ab.regime([dict(rows=[dict(restored=None)])])["kind"], "unknown")
        self.assertEqual(ab.regime([dict(rows=[dict(restored=0, predicted_restore=24576)])])["restored_below_prediction"], 1)
        # the fake server restores 90 % of every prompt, far beyond what this process stored: a repeat run
        out, err = self.raw()
        self.assertEqual(out[-1]["regime"]["kind"], "repeat")
        self.assertIn("repeat regime", err)

    def test_failure_keeps_finished_records(self):
        n = {"posts": 0}
        orig = ab.request

        def flaky(*a, **k):
            n["posts"] += 1
            if n["posts"] == 9:       # the first request of the second task
                raise HTTPError("http://x", 429, "Too Many Requests", Message(), None)
            return orig(*a, **k)
        with patch.object(ab, "request", flaky), patch.object(ab.run_task, "__defaults__",
                                                              (None, flaky, None)):
            out, _ = self.raw(rc=1)
        tasks = [r for r in out if "sha256" in r and "task" in r]
        self.assertEqual([r["task"] for r in tasks], ["fastapi-todo"])
        self.assertEqual(out[1]["failed_task"], "rust-cli")
        self.assertIn("429", out[1]["error"])
        self.assertEqual(len(out[-1]["errors"]), 1)


class AppScopedInvalidationTests(unittest.TestCase):
    def test_app_hash_diff_fails_the_app_phase_only(self):
        sys.path.insert(0, str(ROOT / "tests"))
        from test_warm_bracket import MockEngine
        d = Path(tempfile.mkdtemp(prefix="app-wb-scope-"))
        eng = MockEngine(d)
        try:
            o = d / "s"
            o.mkdir()
            # WW_MOCK_BREAK_HASH breaks app task 0 and needle-free phases' rows; on an app-only plan only app differs
            (o / "plan.json").write_text(json.dumps(wb.parse_plan(
                ["C", "X1:WW_MOCK_SPEED=0.9", "X2:WW_MOCK_BREAK_HASH=1", "C"], "app")))
            with patch.object(wb, "drain", lambda e, **k: None), contextlib.redirect_stdout(io.StringIO()), \
                    patch.dict(os.environ, {"API_KEY": "mock-key-not-a-secret"}):
                rc = wb.main(["run", "--backend", "mock", "--plan", str(o / "plan.json"), "--out", str(o),
                              "--base", eng.base, "--log-file", eng.log, "--prefix-dir", str(d / "prefix")])
        finally:
            eng.close()
        self.assertEqual(rc, 0, (o / "runner.log").read_text())
        arms = {a["name"]: a for a in wb.jsonl(o / "arms.jsonl")}
        x2 = arms["X2"]
        self.assertTrue(x2["hashes_ok"] and x2["ok"])           # the arm stays valid
        self.assertFalse(x2["app_hashes_ok"])
        self.assertIsNone(x2["metrics"]["app_tok_s"])           # app leaves the verdict
        self.assertTrue(x2["metrics"]["app_failed"])
        text, summary = wb.report(o, gate=False)
        self.assertNotEqual(summary["verdicts"]["X2"]["verdict"], "invalid")
        self.assertIn("app phase failed", text)
        self.assertIn("session ok", text)
        self.assertIn("app ref", text)


FROZEN_PLANNING = "cdd947a2890299e8954fdb1734f05c402c19c16068df2ee67d69c89f418ac5e3"  # the planning set's task definitions (turns, canned results): a change re-baselines its hashes


class PlanningSetTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {"WW_API_KEY": KEY, "WW_MODEL_ID": "test-model"})
        self.env.start()

    def tearDown(self):
        self.env.stop()

    def test_set_shape_and_selection(self):
        self.assertEqual(len(ab.PLANNING_TASKS), 4)
        self.assertEqual(ab.TASK_SETS["default"], ab.TASK_IDS)
        self.assertEqual(len(ab.TASK_IDS), 5)
        self.assertFalse(set(ab.PLANNING_IDS) & set(ab.TASK_IDS))
        for t in ab.PLANNING_TASKS:
            self.assertEqual(len(t["turns"]), 3, t["id"])
            self.assertTrue(t["tests"] and t["install"])
            self.assertRegex(t["turns"][0], r"(?i)before (writing |changing |any )|plan|design")
        self.assertEqual(ab.task_names("planning"), ab.PLANNING_IDS)
        self.assertEqual(ab.task_names("default"), ab.TASK_IDS)
        self.assertEqual(ab.task_names("rust-cli,planning,rust-cli"), ["rust-cli", *ab.PLANNING_IDS])
        self.assertEqual(ab.task_names("nope"), ["nope"])
        # the canned results work for the new tasks (first build/test fails, later ones pass)
        t = ab.TASK_BY_ID["plan-fastapi-review"]
        self.assertIn("1 failed", ab.tool_result(t, 0, "run", {"command": "pytest -q"}, 0))
        self.assertIn("10 passed", ab.tool_result(t, 2, "run", {"command": "pytest -q"}, 0))

    def test_planning_tools_set(self):
        """Round 4: the planning tasks with a first instruction to call the run tool, so a task's first request ends in
        a tool call; own ids and projects (distinct prompts), turns 1-2 and canned results unchanged."""
        self.assertEqual(ab.task_names("planning-tools"), ab.PLANNING_TOOLS_IDS)
        self.assertEqual(len(ab.PLANNING_TOOLS_TASKS), len(ab.PLANNING_TASKS))
        for t, base in zip(ab.PLANNING_TOOLS_TASKS, ab.PLANNING_TASKS):
            self.assertEqual(t["id"], base["id"] + "-tools")
            self.assertNotEqual(t["project"], base["project"])
            self.assertEqual(t["turns"][0], ab.TOOLS_FIRST + base["turns"][0])
            self.assertEqual(t["turns"][1:], base["turns"][1:])
            self.assertEqual((t["tests"], t["install"]), (base["tests"], base["install"]))
            self.assertIs(ab.TASK_BY_ID[t["id"]], t)
        self.assertIn("run tool", ab.TOOLS_FIRST)
        self.assertEqual(ab.tool_result(ab.PLANNING_TOOLS_TASKS[0], 0, "run", {"command": "ls -la"}, 0), "")
        # the planning set itself is unchanged (its greedy references stand)
        self.test_frozen_definitions()

    def test_frozen_definitions(self):
        got = ab.hashlib.sha256(json.dumps(ab.PLANNING_TASKS, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        self.assertEqual(got, FROZEN_PLANNING)

    def first_prompts(self, history):
        """The messages of each planning task's first request (a stub request that stops after it)."""
        seen = []

        def stub(base, key, messages, max_tokens, model, extra=None, metrics_fn=None):
            seen.append((json.dumps(messages, ensure_ascii=False), extra, max_tokens))
            raise StopIteration

        args = ab.argparse.Namespace(requests_per_turn=4, max_tokens=8192, base="http://x", model="m",
                                     tool_delay=0.5, effort=None, thinking="on", temperature=0.0)
        for t in ab.PLANNING_TASKS:
            with self.assertRaises(StopIteration):
                ab.run_task(t, args, KEY, do_request=stub, session=ab.new_session(ah.generate(history)))
        return seen

    def test_prompts_deterministic_and_sized(self):
        a, b = self.first_prompts(40000), self.first_prompts(40000)
        self.assertEqual(a, b)
        for (_, extra, max_tokens) in a:
            self.assertEqual((extra, max_tokens), ({"thinking": {"type": "enabled"}, "think_style": "none"}, 8192))
        # character-ratio estimates of the first user turn: the review task carries the ~1.8k-token module
        turn = {t["id"]: ab.user_tokens(t["turns"][0]) for t in ab.PLANNING_TASKS}
        self.assertTrue(1500 <= turn["plan-fastapi-review"] <= 2600, turn)
        for tid, n in turn.items():
            if tid != "plan-fastapi-review":
                self.assertTrue(150 <= n <= 700, (tid, n))
        # the first prompt is the 40k history plus system and the turn
        hist = ah.size(ah.generate(40000))
        for (msgs, _, _), t in zip(a, ab.PLANNING_TASKS):
            self.assertIn(t["project"], msgs)
        self.assertTrue(39000 <= hist <= 41000, hist)
        enc = real_counter()
        if enc is not None:  # real tokenizer: the module is 1.6k-2.0k tokens
            self.assertTrue(1600 <= enc(ab.FASTAPI_INVENTORY) <= 2000)

    def test_temperature_body_and_settings(self):
        args = ab.argparse.Namespace(effort=None, thinking="on", temperature=0.0)
        self.assertNotIn("temperature", ab.request_extra(args))   # greedy bodies unchanged
        args.temperature = 1.0
        self.assertEqual(ab.request_extra(args)["temperature"], 1.0)
        srv = FakeServer(require_key=True)
        try:
            for temp, gate in (("0", True), ("1", False)):
                out, err = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    rc = ab.main(["--base", srv.base, "--model", "test-model", "--tasks", "plan-rust-async",
                                  "--temperature", temp, "--tokenizer", "/nonexistent", *ab.SHORT_ARGS])
                self.assertEqual(rc, 0)
                s = json.loads(out.getvalue().splitlines()[-1])
                self.assertEqual((s["settings"]["temperature"], s["identity_gate"]), (float(temp), gate))
                self.assertEqual(srv.bodies[-1]["temperature"], float(temp))
                self.assertIn("all", err.getvalue())
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                ab.main(["--base", srv.base, "--temperature", "3"])
        finally:
            srv.close()


# sha256 of the first request's messages of every task (ALL_TASKS order), history 0 then 40000, "\n"-joined: the plain
# fixture's prompts as before --think-style existed (a change re-baselines every greedy hash)
FROZEN_PLAIN_PROMPTS = "453fe4a05efa34ea10ac5d7b1f3401ab865518a9d297c11bd69beefa97307b99"


class ThinkStyleTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {"WW_API_KEY": KEY, "WW_MODEL_ID": "test-model"})
        self.env.start()

    def tearDown(self):
        self.env.stop()

    def first_prompts(self, **style):
        seen = []

        def stub(base, key, messages, max_tokens, model, extra=None, metrics_fn=None):
            seen.append(json.dumps(messages, ensure_ascii=False))
            raise StopIteration

        args = ab.argparse.Namespace(requests_per_turn=4, max_tokens=8192, base="http://x", model="m",
                                     tool_delay=0.5, effort=None, thinking="on", temperature=0.0, **style)
        for history in (0, 40000):
            # the sets the frozen hash covers (planning-tools, round 4, is derived from planning: test_planning_tools_set)
            for t in ab.TASKS + ab.PLANNING_TASKS:
                with self.assertRaises(StopIteration):
                    ab.run_task(t, args, KEY, do_request=stub, session=ab.new_session(ah.generate(history)))
        return seen

    def test_plain_prompts_are_byte_identical(self):
        for style in ({}, {"think_style": "none"}):
            got = self.first_prompts(**style)
            self.assertEqual(len(got), 2 * len(ab.TASKS + ab.PLANNING_TASKS))
            self.assertEqual(ab.hashlib.sha256("\n".join(got).encode()).hexdigest(), FROZEN_PLAIN_PROMPTS, style)
        self.assertEqual(ab.think_styles.apply("S", "none"), "S")
        self.assertEqual(ab.think_styles.tag("none"), "")

    def test_requests_name_the_style_explicitly(self):
        # explicit think_style: "none" stays plain on a terse-default engine (production), API.md "Reasoning style"
        for style, want in (({}, "none"), ({"think_style": "none"}, "none"), ({"think_style": "terse"}, "terse")):
            extras = []

            def stub(base, key, messages, max_tokens, model, extra=None, metrics_fn=None):
                extras.append(extra)
                raise StopIteration

            args = ab.argparse.Namespace(requests_per_turn=4, max_tokens=8192, base="http://x", model="m",
                                         tool_delay=0.5, effort=None, thinking="on", temperature=0.0, **style)
            with self.assertRaises(StopIteration):
                ab.run_task(ab.ALL_TASKS[0], args, KEY, do_request=stub, session=ab.new_session())
            self.assertEqual(extras[0]["think_style"], want, style)
            self.assertEqual(extras[0]["thinking"], {"type": "enabled"})

    def test_terse_prepends_the_instruction_once(self):
        text = ab.think_styles.text("terse")
        self.assertTrue(text and "bullet" in text and "compact" in text)
        plain, terse = self.first_prompts(), self.first_prompts(think_style="terse")
        for p, t in zip(plain, terse):
            pm, tm = json.loads(p), json.loads(t)
            self.assertEqual(tm[0]["content"], text + "\n\n" + pm[0]["content"])
            self.assertEqual(tm[1:], pm[1:])          # history and turns untouched
            self.assertEqual(t.count(json.dumps(text, ensure_ascii=False)[1:-1]), 1)

    def test_terse_run_meta_hash_keys_and_every_request(self):
        srv = FakeServer(require_key=True)
        try:
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                rc = ab.main(["--base", srv.base, "--model", "test-model", "--tasks", "plan-rust-async",
                              "--think-style", "terse", "--tokenizer", "/nonexistent", *ab.SHORT_ARGS])
            self.assertEqual(rc, 0)
            lines = [json.loads(l) for l in out.getvalue().splitlines()]
            s, rec = lines[-1], next(l for l in lines if l.get("task") == "plan-rust-async")
            self.assertEqual(s["settings"]["think_style"], "terse")
            self.assertEqual(s["think_style_text"], ab.think_styles.text("terse"))
            self.assertEqual(rec["think_style"], "terse")
            self.assertEqual(list(s["hashes"]), ["plan-rust-async~terse"])   # a new reference, not the plain key
            self.assertEqual(ab.job_name(rec), "plan-rust-async~terse")
            text = ab.think_styles.text("terse")
            self.assertTrue(len(srv.bodies) > 1)
            for b in srv.bodies:                       # every request of the conversation: once, in the system message
                self.assertTrue(b["messages"][0]["content"].startswith(text))
                self.assertEqual(sum(text in (m.get("content") or "") for m in b["messages"]), 1)
            # the plain run: no style fields on the record, plain hash key, settings say none
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                ab.main(["--base", srv.base, "--model", "test-model", "--tasks", "plan-rust-async",
                         "--tokenizer", "/nonexistent", *ab.SHORT_ARGS])
            lines = [json.loads(l) for l in out.getvalue().splitlines()]
            rec = next(l for l in lines if l.get("task") == "plan-rust-async")
            self.assertNotIn("think_style", rec)
            self.assertEqual(list(lines[-1]["hashes"]), ["plan-rust-async"])
            self.assertEqual(lines[-1]["settings"]["think_style"], "none")
            self.assertNotIn("think_style_text", lines[-1])
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                ab.main(["--base", srv.base, "--think-style", "verbose"])
        finally:
            srv.close()


class ToolCallValidityTests(unittest.TestCase):
    def test_tool_call_error(self):
        ok = ab.tool_call_error
        self.assertIsNone(ok({"name": "write_file", "arguments": '{"path": "a", "content": "b"}'}))
        self.assertIsNone(ok({"name": "run", "arguments": '{"command": "pytest -q"}'}))
        self.assertIn("unknown tool", ok({"name": "rm", "arguments": "{}"}))
        self.assertIn("not a JSON object", ok({"name": "run", "arguments": '{"command": '}))
        self.assertIn("not a JSON object", ok({"name": "run", "arguments": '["ls"]'}))
        self.assertIn("'content'", ok({"name": "write_file", "arguments": '{"path": "a"}'}))
        self.assertIn("'path'", ok({"name": "read_file", "arguments": '{"path": 3}'}))

    def test_counted_per_row_task_and_summary(self):
        srv = FakeServer(require_key=True)
        try:
            out = io.StringIO()
            with patch.dict(os.environ, {"WW_API_KEY": KEY, "WW_MODEL_ID": "test-model"}), \
                    contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(ab.main(["--base", srv.base, "--model", "test-model", "--tasks", "rust-cli",
                                          "--tokenizer", "/nonexistent", *ab.SHORT_ARGS]), 0)
            lines = [json.loads(l) for l in out.getvalue().splitlines()]
            rec, s = next(l for l in lines if l.get("task") == "rust-cli"), lines[-1]
            self.assertTrue(rec["tool_calls"] > 0)
            self.assertEqual((rec["tool_call_errors"], s["tool_call_errors"]), (0, 0))
            self.assertEqual(s["tool_calls"], rec["tool_calls"])
            self.assertTrue(all(r["tool_call_errors"] == [] for r in rec["rows"]))
        finally:
            srv.close()


class ThinkingOnlySegmentTests(unittest.TestCase):
    def test_length_stop_inside_reasoning_is_all_thinking(self):
        probe = {k: 0 for k in ab.PROBE_KEYS} | {k: [0] * 10 for k in ab.PROBE_LISTS}
        m0 = dict(batch_steps=100, spec_probe=probe)
        m1 = dict(batch_steps=400, spec_probe=dict(probe, steps_drafted=250, drafted_accepted=300))
        out = dict(m0=m0, m1=m1, visible_mark=None, visible_first=None)
        r = dict(restored=0, prompt_tokens=10, thinking_tokens=8192, visible_tokens=0)
        res = ab.segment_steps(out, r)
        self.assertEqual((res["thinking_steps"], res["visible_steps"]), (299, 0))
        self.assertEqual(res["thinking_probe"]["steps_drafted"], 250)
        self.assertNotIn("visible_probe", res)
        # without thinking, the request stays visible
        res = ab.segment_steps(out, dict(r, thinking_tokens=0))
        self.assertEqual(res["visible_steps"], 299)
        self.assertNotIn("thinking_steps", res)


class PlanningReportTests(unittest.TestCase):
    def test_parity_model_matches_session_b(self):
        # session B, default set: p 0.333, q 0.233, f 0.53 %, S 12.87 ms -> +0.13 % / +0.10 % at 0.75 ms
        self.assertAlmostEqual(ab.tree_gain(0.333, 0.233, 0.0053, 12.87, 0.75), 0.0013, places=4)
        self.assertAlmostEqual(ab.tree_gain_parity(0.333, 0.233, 0.0053, 12.87, 0.75), 0.0010, places=4)
        # h = 1: phi = 1, the parity-limited model equals the free one
        self.assertAlmostEqual(ab.tree_gain_parity(1.0, 0.0, 0.3, 15.0, 0.75), ab.tree_gain(1.0, 0.0, 0.3, 15.0, 0.75))

    def test_segment_rates_and_report(self):
        probe = dict(steps_gated=4, gated_top1_hit=1, gated_top2_hit=1, gated_top4_hit=3, steps_drafted=6,
                     steps_other=0, drafted_proposed=30, drafted_accepted=12, gated_time_ms=61.0,
                     drafted_time_ms=90.0, other_time_ms=0.0, probe_ms=1.0, committed_prob_sum=1.2,
                     confidence_hist=[0, 0, 4] + [0] * 7, confidence_top1_hit=[0, 0, 1] + [0] * 7)
        rows = [dict(output_tokens=40, reasoning_tokens=30, thinking_tokens=30, visible_tokens=10, thinking_s=1.0,
                     visible_s=0.5, thinking_steps=10, visible_steps=5, thinking_probe=probe, visible_probe=probe)]
        g = ab.segment_summary(rows)
        self.assertEqual((g["thinking_drafted_accepted_per_step"], g["thinking_drafted_proposed_per_step"]), (2.0, 5.0))
        self.assertEqual(g["visible_probe_rates"]["p"], 0.25)
        self.assertIn("0.75", g["thinking_probe_rates"]["tree2_gain_parity"])
        rec = dict(task="plan-rust-async", project="sync-cli-async", segments=g, decode_tok_s=120.0,
                   tokens_per_step=2.5, thinking_share=0.75, accepted_per_step=1.5, proposed_per_step=4.0,
                   probe_rates=ab.probe_rates(probe))
        s = dict(rec, summary=True, settings=dict(temperature=1.0), identity_gate=False,
                 probe=ab.probe_add([probe]))
        lines = ab.report_lines([rec], s)
        self.assertIn("not an identity gate", lines[0])
        self.assertTrue(lines[2].startswith("plan-rust-async") and lines[3].startswith("all"))
        self.assertIn("2.00/5.00", lines[2])
        self.assertIn("1.50/4.00", lines[2])
        self.assertTrue(any(x.startswith("  thinking segment") for x in lines))
        self.assertIn("histogram", lines[-1])


if __name__ == "__main__":
    unittest.main()
