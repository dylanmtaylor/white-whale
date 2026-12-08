"""Warm bracket harness (benchmarks/harness/warm_bracket.py): plan parser, metrics deltas, bracket verdicts,
and a full mock run against mock_engine.py (runtime-flags endpoint spec) on the CPU."""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

HARNESS = Path(__file__).resolve().parents[1] / "benchmarks" / "harness"
sys.path.insert(0, str(HARNESS))
import mock_engine  # noqa: E402
import warm_bracket as wb  # noqa: E402

KEY = "mock-key-not-a-secret"


class PlanTests(unittest.TestCase):
    def test_controls_arms_gates_and_value_continuation(self):
        p = wb.parse_plan(["C", "X1:DS4_A=1", "X2:DS4_UPLOAD_STREAM=attn,route,DS4_B=", "C",
                           "GATE:G1:DS4_A=0", "C"])
        names = [a["name"] for a in p["arms"]]
        self.assertEqual(names, ["C1", "X1", "X2", "C2", "G1", "C3"])
        x2 = p["arms"][2]
        self.assertEqual(x2["set"], {"DS4_UPLOAD_STREAM": "attn,route", "DS4_B": ""})
        self.assertTrue(p["arms"][4]["gate"])
        self.assertEqual(p["warnings"], [])
        self.assertEqual(p["phases"], ["c6", "c1", "25k"])

    def test_explicit_control_names_and_single_string(self):
        p = wb.parse_plan(["C2 X:DS4_A=1 C"])
        self.assertEqual([a["name"] for a in p["arms"]], ["C2", "X", "C1"])

    def test_errors(self):
        for specs, msg in ((["X:DS4_A=1"], "at least one control"),
                           (["C", "X:DS4_A=1", "X:DS4_B=1", "C"], "duplicate"),
                           (["C", "X:ds4_a=1"], "bad flag"),
                           (["C", "X:"], "empty token"),
                           (["C", "X:DS4_A=1,DS4_A=2"], "twice"),
                           (["C", "X"], "expected C"),
                           (["C", "C7:DS4_A=1"], "reserved"),
                           (["C", "GATE:C"], "implicit"),
                           (["C", "X:junk,DS4_A=1"], "no FLAG=")):
            with self.subTest(specs=specs), self.assertRaisesRegex(wb.PlanError, msg):
                wb.parse_plan(specs)
        with self.assertRaisesRegex(wb.PlanError, "PHASES"):
            wb.parse_plan(["C"], "c6,c9")

    def test_warnings_for_unbracketed_and_session_wide(self):
        p = wb.parse_plan(["X1:DS4_A=1", "C", "X2:DS4_STEP_TIMING=0"])
        w = " | ".join(p["warnings"])
        self.assertIn("X1: no control on one side", w)
        self.assertIn("X2: no control on one side", w)
        self.assertIn("session-wide", w)
        self.assertIn("first warm arm is not a control", w)

    def test_neighbours_skip_gate_arms(self):
        p = wb.parse_plan(["C", "X1:DS4_A=1", "GATE:G:DS4_A=2", "X2:DS4_B=1", "C"])
        warm = [a for a in p["arms"] if not a["gate"]]
        self.assertEqual(wb.neighbours(warm, "X2"), ("C1", "C2"))
        self.assertEqual(wb.neighbours(warm, "C1"), (None, "C2"))

    def test_expected_flags_unset_equals_absent(self):
        boot = {"DS4_A": "1", "DS4_B": "attn,route"}
        exp = wb.expected_flags(boot, {"set": {"DS4_A": "", "DS4_C": "2"}})
        self.assertEqual(exp, {"DS4_B": "attn,route", "DS4_C": "2"})
        self.assertEqual(wb.flag_mismatches(exp, {"DS4_A": "", "DS4_B": "attn,route", "DS4_C": "2"}), {})
        self.assertEqual(wb.flag_mismatches(exp, {"DS4_B": "attn", "DS4_C": "2"}),
                         {"DS4_B": ("attn,route", "attn")})


class MetricsTests(unittest.TestCase):
    def test_delta_counters_nested_lists_and_gauges(self):
        before = {"batch_steps": 100, "peak_active": 6, "active": 0, "decode_arena": {"decode_expert_fills": 10,
                  "enabled": True}, "decode_arena_v2": {"arena_v2_hits": 5, "arena_v2_high_water": 9},
                  "meminfo_cache": {"real_by_reason": [1, 2]}, "hop_fusion_tp_wait_us": 1.5,
                  "decode_moe": {"path": "resident-wait"}, "runtime_flags_generation": 3,
                  "runtime_flags": {"generation": 3, "changed": {"DS4_A": "1"}}}
        after = {"batch_steps": 160, "peak_active": 6, "active": 6, "decode_arena": {"decode_expert_fills": 25,
                 "enabled": True}, "decode_arena_v2": {"arena_v2_hits": 9, "arena_v2_high_water": 12},
                 "meminfo_cache": {"real_by_reason": [4, 2]}, "hop_fusion_tp_wait_us": 4.0, "new_counter": 7,
                 "decode_moe": {"path": "resident-wait"}, "runtime_flags_generation": 3,
                 "runtime_flags": {"generation": 3, "changed": {"DS4_A": "1"}}}
        d = wb.metrics_delta(before, after)
        self.assertEqual(d, {"batch_steps": 60, "decode_arena.decode_expert_fills": 15,
                             "decode_arena_v2.arena_v2_hits": 4, "meminfo_cache.real_by_reason.0": 3,
                             "meminfo_cache.real_by_reason.1": 0, "hop_fusion_tp_wait_us": 2.5, "new_counter": 7})

    def test_timestamps_and_step_timing_window(self):
        self.assertAlmostEqual(wb.ts_epoch("2026-12-07T19:05:47.123456789Z") % 1, 0.123456, places=5)
        t = wb.ts_epoch("2026-12-07T19:05:47Z")
        log = "\n".join([
            "2026-12-07T19:05:40.000000001Z step-timing steps=256 sessions=6.00 base_rows=30.0 draft_width=37.0 "
            "draft_ms=7.00 forward_ms=99.00 finish_ms=1.90",
            "2026-12-07T19:05:48.500000000Z step-timing steps=256 sessions=6.00 base_rows=36.0 draft_width=37.0 "
            "draft_ms=7.00 forward_ms=41.00 finish_ms=1.90",
            "2026-12-07T19:05:49.000000000Z other line",
            "2026-12-07T19:05:50.000000000Z step-timing steps=256 sessions=5.00 base_rows=30.0 draft_width=35.0 "
            "draft_ms=6.00 forward_ms=43.00 finish_ms=2.10"])
        st = wb.step_timing(log, t, t + 10)
        self.assertEqual(st["n"], 2)
        self.assertEqual(st["forward_ms"], 42.0)
        self.assertEqual(st["base_rows"], 33.0)
        self.assertIsNone(wb.step_timing(log, t + 20, t + 30))

    def test_step_timing_from_metrics_block(self):
        d = {"step_timing.steps": 200, "step_timing.forward_ms_sum": 8400.0, "step_timing.rows_sum": 7200.0}
        st = wb.step_timing_metrics(d)
        self.assertEqual((st["forward_ms"], st["base_rows"], st["source"]), (42.0, 36.0, "metrics"))
        self.assertIsNone(wb.step_timing_metrics({}))

    def coding(self, spans, clients, bad=None):
        recs = []
        for w, s in enumerate(spans):
            rows = [dict(sha256=wb.A1[i] + "0" * 56) for i in range(clients)]
            if bad == w:
                rows[0]["sha256"] = "ffffffff" + "0" * 56
            recs.append(dict(wave=w, warmup=not w, aggregate_decode_tok_s=clients * 767 / s, decode_span_s=s,
                             rows=rows))
        return recs

    def test_c1_step_ms_matches_r73_summary(self):
        # r73 C: C1 decode spans 2.82 / 2.789 / 2.782 s, 363 batch steps over 3 waves -> 23.02 ms, 6.35 tok/step
        ps = wb.phase_summary("c1", self.coding([2.82, 2.789, 2.782], 1), {"batch_steps": 363}, "", 0, 1)
        self.assertEqual((ps["step_ms"], ps["tokens_per_step"], ps["steps_per_wave"]), (23.02, 6.35, 121.0))
        self.assertTrue(ps["hashes"]["ok"])
        self.assertEqual((ps["hashes"]["good"], ps["hashes"]["total"]), (3, 3))

    def test_coding_hash_diff_reported(self):
        ps = wb.phase_summary("c6", self.coding([12.0, 11.0, 11.2], 6, bad=2), {"batch_steps": 510,
                              "decode_arena.decode_expert_fills": 99}, "", 0, 1)
        self.assertFalse(ps["hashes"]["ok"])
        self.assertEqual(ps["hashes"]["first_diff"], [2, 0, "ffffffff"])
        self.assertEqual(ps["fills"], 99)

    def test_25k_signature_against_reference(self):
        ref = {0: {"rows": [{"content_sha256": "a", "reasoning_sha256": "b"}]},
               1: {"rows": [{"content_sha256": "c", "reasoning_sha256": "d"}]}}
        recs = [dict(wave=0, warmup=True, shared_tok_s=600.0, rows=[{"content_sha256": "a", "reasoning_sha256": "b"}]),
                dict(wave=1, warmup=False, shared_tok_s=700.0, rows=[{"content_sha256": "c", "reasoning_sha256": "X"}])]
        ps = wb.phase_summary("25k", recs, {}, "", 0, 1, ref=ref)
        self.assertEqual(ps["tok_s"], 700.0)
        self.assertEqual((ps["hashes"]["ok"], ps["hashes"]["good"]), (False, 1))


def arm(name, control, c1=None, c6=None, k25=None, ok=True, clean=False, c6step=None):
    return dict(name=name, control=control, ok=ok, metrics=dict(c1_step_ms=c1, c6_forward_ms=c6, c6_step_ms=c6step,
                k25_tok_s=k25, clean_forward=clean))


class VerdictTests(unittest.TestCase):
    def test_beats_mixed_worse_invalid_nobracket(self):
        arms = [arm("C1", True, 20.0, 41.0, 700.0, clean=True), arm("X1", False, 19.0, 40.0, 720.0, clean=True),
                arm("X2", False, 19.0, 42.0, 700.0, clean=True), arm("X3", False, 21.0, 42.0, 690.0, clean=True),
                arm("X4", False, 18.0, 39.0, 750.0, ok=False, clean=True), arm("C2", True, 20.2, 41.2, 705.0, clean=True),
                arm("X5", False, 18.0, 39.0, 750.0, clean=True)]
        v = wb.bracket(arms)
        self.assertEqual(v["X1"]["verdict"], "beats both neighbouring controls")
        self.assertTrue(v["X1"]["beats_both"])
        self.assertEqual(v["X1"]["metrics"]["c1_step_ms"]["controls"], [20.0, 20.2])
        self.assertEqual(v["X2"]["verdict"], "mixed")
        self.assertFalse(v["X2"]["beats_both"])
        self.assertEqual(v["X3"]["verdict"], "worse than both")
        self.assertEqual(v["X4"]["verdict"], "invalid")
        self.assertEqual(v["X5"]["verdict"], "no-bracket")

    def test_between_controls_is_not_a_win(self):
        v = wb.bracket([arm("C1", True, 20.0, 41.0, 700.0, clean=True), arm("X", False, 20.1, 41.1, 702.0, clean=True),
                        arm("C2", True, 20.2, 41.2, 705.0, clean=True)])
        self.assertEqual(v["X"]["verdict"], "not better than both")

    def test_log_sourced_forward_uses_c6_step_ms(self):
        # forward ms (log windows straddling arms) says win, client-span step ms says loss -> step ms decides
        arms = [arm("C1", True, c6=41.0, c6step=50.0), arm("X", False, c6=40.0, c6step=51.0),
                arm("C2", True, c6=41.0, c6step=50.5)]
        v = wb.bracket(arms)
        self.assertEqual(v["X"]["metrics"]["c6_ms"]["arm"], 51.0)
        self.assertEqual(v["X"]["verdict"], "worse than both")

    def test_control_spread(self):
        sp = wb.control_spread([arm("C1", True, 20.0), arm("X", False, 1.0), arm("C2", True, 21.0)])
        self.assertEqual(sp["c1_step_ms"]["spread_pct"], 4.88)


class FaultTests(unittest.TestCase):
    def session(self, backend, hang=None):
        s = wb.Session.__new__(wb.Session)
        s.backend, s.hang = backend, hang
        return s

    def test_xid_change_hang_and_dead_container_are_faults(self):
        b = types.SimpleNamespace(running=lambda: True, xid_count=lambda: 3, logs_since=lambda t: "")
        self.assertEqual(self.session(b).check_fault(0, 3, "x"), 3)
        with self.assertRaisesRegex(wb.Fault, "Xid count 2 -> 3"):
            self.session(b).check_fault(0, 2, "x")
        with tempfile.TemporaryDirectory() as d:
            h = Path(d) / "HANG-session"
            h.write_text("stall")
            with self.assertRaisesRegex(wb.Fault, "hang watchdog"):
                self.session(b, h).check_fault(0, 3, "x")
        dead = types.SimpleNamespace(running=lambda: False, xid_count=lambda: 0,
                                     logs_since=lambda t: "2026-12-07T00:00:00Z Warp MMU fault")
        with self.assertRaisesRegex(wb.Fault, "not running.*fatal log line"):
            self.session(dead).check_fault(0, 0, "x")


    def test_docker_logs_since_is_zone_independent(self):
        # docker parses a zone-less ISO --since in LOCAL time: on a UTC-8 host that is 8 h in the future and every
        # fatal-line scan came back empty. The backend passes epoch seconds instead.
        cmd = wb.DockerBackend().logs_cmd(1796694668.25)
        self.assertEqual(cmd[:4], ["docker", "logs", "-t", "--since"])
        self.assertEqual(float(cmd[4]), 1796694666.25)
        self.assertNotIn("T", cmd[4])


class MockEngine:
    def __init__(self, d, **opts):
        ns = types.SimpleNamespace(port=0, log=str(Path(d) / "engine.log"), prefix_dir=str(Path(d) / "prefix"),
                                   conflict_once=False, step_timing_metrics=False, reset_step_timing=False)
        vars(ns).update(opts)
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), None)
        ns.port = self.srv.server_address[1]
        self.srv.RequestHandlerClass = mock_engine.handler(mock_engine.State(ns), KEY)
        self.base, self.log = f"http://127.0.0.1:{ns.port}", ns.log
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


class MockRunTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.env = patch.dict(os.environ, {"API_KEY": KEY})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def run_session(self, specs, out="s1", **opts):
        eng = MockEngine(self.d, **opts)
        try:
            o = self.d / out
            o.mkdir()
            (o / "plan.json").write_text(json.dumps(wb.parse_plan(specs)))
            with patch.object(wb, "drain", lambda e, **k: None), contextlib.redirect_stdout(io.StringIO()):
                rc = wb.main(["run", "--backend", "mock", "--plan", str(o / "plan.json"), "--out", str(o),
                              "--base", eng.base, "--log-file", eng.log, "--prefix-dir", str(self.d / "prefix")])
            return rc, o, eng
        finally:
            eng.close()

    def test_auth_and_endpoint_errors(self):
        eng = MockEngine(self.d)
        try:
            self.assertEqual(wb.Engine(eng.base, "wrong").req("GET", "/admin/flags")[0], 401)
            e = wb.Engine(eng.base, KEY)
            self.assertEqual(e.req("POST", "/admin/flags", {"set": {"DS4_MOE_CACHE_GIB": "70"}})[0], 400)
            self.assertEqual(e.req("POST", "/admin/flags", {"set": {"DS4_NOPE": "1"}})[0], 400)
            st, r = e.req("POST", "/admin/flags", {"set": {"DS4_MOCK_SPEED": "abc"}})
            self.assertEqual(st, 400)
            self.assertEqual(e.flags()["generation"], 0)   # nothing applied
            with self.assertRaisesRegex(wb.ArmError, "rejected"):
                wb.apply_arm(e, {"name": "X", "set": {"DS4_MOCK_SPEED": "abc"}}, e.flags()["flags"])
        finally:
            eng.close()

    def test_409_is_retried_after_drain(self):
        eng = MockEngine(self.d, conflict_once=True)
        try:
            e = wb.Engine(eng.base, KEY)
            drains = []
            rec = wb.apply_arm(e, {"name": "X", "set": {"DS4_SPLIT_ARGMAX": "0"}}, e.flags()["flags"],
                               drain_fn=lambda: drains.append(1))
            self.assertEqual(drains, [1])
            self.assertEqual(rec["set"]["retries_409"], 1)
            self.assertEqual(rec["effective"]["DS4_SPLIT_ARGMAX"], "0")
            self.assertEqual(rec["generation"], 2)
        finally:
            eng.close()

    def test_full_mock_session_and_report(self):
        specs = ["C", "X1:DS4_MOCK_SPEED=0.9", "X2:DS4_MOCK_SPEED=1.05", "C", "X3:DS4_MOCK_BREAK_HASH=1",
                 "X4:DS4_UPLOAD_STREAM=attn", "GATE:G:DS4_FAST_ATTN_V2=0", "C"]
        rc, o, _ = self.run_session(specs, step_timing_metrics=True)
        self.assertEqual(rc, 0)
        arms = wb.jsonl(o / "arms.jsonl")
        self.assertEqual([a["name"] for a in arms], ["C1", "X1", "X2", "C2", "X3", "X4", "C3"])
        gens = [a["generation"] for a in arms]
        self.assertEqual(gens, sorted(gens))
        self.assertEqual(arms[5]["effective_changed"], {"DS4_UPLOAD_STREAM": "attn"})
        self.assertFalse(arms[4]["hashes_ok"])
        self.assertTrue(all(a["hashes_ok"] for i, a in enumerate(arms) if i != 4))
        self.assertEqual(arms[1]["phases"]["c6"]["step_timing"]["source"], "metrics")
        meta = json.loads((o / "session.json").read_text())
        self.assertFalse(meta["prime_result"]["restored"])
        self.assertTrue(meta["prime_result"]["prime"]["hashes_ok"])
        text, summary = wb.report(o, wt=str(wb.REPO), image="img:test")
        self.assertEqual(summary["verdicts"]["X1"]["verdict"], "beats both neighbouring controls")
        self.assertEqual(summary["verdicts"]["X2"]["verdict"], "worse than both")
        self.assertEqual(summary["verdicts"]["X3"]["verdict"], "invalid")
        self.assertEqual(summary["winners"], ["X1"])
        self.assertIn("C1 ", text)
        gs = (o / "gate_cmds.sh").read_text()
        self.assertIn("GX1:gate,", gs)
        self.assertIn("DS4_MOCK_SPEED=0.9", gs)
        self.assertIn("GG:gate,", gs)
        self.assertIn("GC:gate,", gs)
        self.assertIn("GCC:gate,", gs)
        self.assertEqual(subprocess.run(["bash", "-n", str(o / "gate_cmds.sh")]).returncode, 0)
        # second session on the same prefix tier: the prime restores
        rc, o2, _ = self.run_session(["C", "X:DS4_MOCK_SPEED=0.9", "C"], out="s2")
        self.assertEqual(rc, 0)
        self.assertTrue(json.loads((o2 / "session.json").read_text())["prime_result"]["restored"])

    def test_fault_stops_the_session(self):
        rc, o, _ = self.run_session(["C", "X1:DS4_MOCK_FAULT=1", "C"])
        self.assertEqual(rc, 3)
        self.assertIn("fatal log line", (o / "FAULT").read_text())
        self.assertEqual([a["name"] for a in wb.jsonl(o / "arms.jsonl")], ["C1"])

    def test_non_switchable_flag_aborts_before_prime(self):
        rc, o, _ = self.run_session(["C", "X1:DS4_MOE_CACHE_GIB=70", "C"])
        self.assertEqual(rc, 4)
        self.assertIn("not switchable", (o / "ARM-ERROR").read_text())
        self.assertFalse((o / "prime.jsonl").exists())


class ScriptTests(unittest.TestCase):
    def test_bash_syntax_and_dry_run(self):
        sh = HARNESS / "warm_bracket.sh"
        self.assertEqual(subprocess.run(["bash", "-n", str(sh)]).returncode, 0)
        env = {k: v for k, v in os.environ.items() if k != "SHELLOPTS"} | {"DS4_IMAGE": "img:test"}
        r = subprocess.run(["bash", str(sh), "--dry-run", "C", "X:DS4_A=1", "C"], capture_output=True, text=True,
                           env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('-d \'{"set": {"DS4_A": "1"}}\' http://127.0.0.1:8001/admin/flags', r.stdout)
        self.assertIn("/admin/flags/reset", r.stdout)
        self.assertIn('Bearer $API_KEY', r.stdout)
        bad = subprocess.run(["bash", str(sh), "--dry-run", "X:DS4_A=1"], capture_output=True, text=True, env=env)
        self.assertEqual(bad.returncode, 2)


if __name__ == "__main__":
    unittest.main()
