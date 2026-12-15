"""Warm bracket harness (benchmarks/harness/warm_bracket.py): plan parser, metrics deltas, bracket verdicts,
and a full mock run against mock_engine.py (runtime-flags endpoint spec) on the CPU."""
import _sandbox  # noqa: F401,I001  (first import: the test sandbox, tests/_sandbox.py)
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
HARNESS = REPO / "benchmarks" / "harness"
sys.path.insert(0, str(HARNESS))
import mock_engine  # noqa: E402
import warm_bracket as wb  # noqa: E402

KEY = "mock-key-not-a-secret"


class PlanTests(unittest.TestCase):
    def test_controls_arms_gates_and_value_continuation(self):
        p = wb.parse_plan(["C", "X1:WW_A=1", "X2:WW_UPLOAD_STREAM=attn,route,WW_B=", "C",
                           "GATE:G1:WW_A=0", "C"])
        names = [a["name"] for a in p["arms"]]
        self.assertEqual(names, ["C1", "X1", "X2", "C2", "G1", "C3"])
        x2 = p["arms"][2]
        self.assertEqual(x2["set"], {"WW_UPLOAD_STREAM": "attn,route", "WW_B": ""})
        self.assertTrue(p["arms"][4]["gate"])
        self.assertEqual(p["warnings"], [])
        self.assertEqual(p["phases"], ["c6", "c1", "25k"])

    def test_explicit_control_names_and_single_string(self):
        p = wb.parse_plan(["C2 X:WW_A=1 C"])
        self.assertEqual([a["name"] for a in p["arms"]], ["C2", "X", "C1"])

    def test_errors(self):
        for specs, msg in ((["X:WW_A=1"], "at least one control"),
                           (["C", "X:WW_A=1", "X:WW_B=1", "C"], "duplicate"),
                           (["C", "X:ds4_a=1"], "bad flag"),
                           (["C", "X:"], "empty token"),
                           (["C", "X:WW_A=1,WW_A=2"], "twice"),
                           (["C", "X"], "expected C"),
                           (["C", "C7:WW_A=1"], "reserved"),
                           (["C", "GATE:C"], "implicit"),
                           (["C", "X:junk,WW_A=1"], "no FLAG=")):
            with self.subTest(specs=specs), self.assertRaisesRegex(wb.PlanError, msg):
                wb.parse_plan(specs)
        with self.assertRaisesRegex(wb.PlanError, "PHASES"):
            wb.parse_plan(["C"], "c6,c9")

    def test_arm_scoped_phases(self):
        p = wb.parse_plan(["C", "S@plan1:WW_CONFIDENCE_POLICY_SOLO=cap:3", "C@plan1", "X:WW_A=1", "C"], "c1,plan1")
        self.assertEqual([(a["name"], a["phases"]) for a in p["arms"]],
                         [("C1", None), ("S", ["plan1"]), ("C2", ["plan1"]), ("X", None), ("C3", None)])
        self.assertEqual(p["arms"][1]["set"], {"WW_CONFIDENCE_POLICY_SOLO": "cap:3"})
        self.assertEqual(p["warnings"], ["X: control C2 does not run c1; those metrics get no verdict"])
        # a policy with a comma-separated depth list keeps its value (continuation tokens)
        d = wb.parse_plan(["C", "D@plan1:WW_CONFIDENCE_POLICY=depth:0.3,0.4/cap:5", "C"], "plan1")
        self.assertEqual(d["arms"][1]["set"], {"WW_CONFIDENCE_POLICY": "depth:0.3,0.4/cap:5"})
        for specs, phases, msg in ((["C", "S@plan1:WW_A=1", "C"], "c1", "not in PHASES"),
                                   (["C", "S@nope:WW_A=1", "C"], "c1", "unknown phase"),
                                   (["C", "S@:WW_A=1", "C"], "c1", "expected NAME@PHASE"),
                                   (["C", "S@c1+c1:WW_A=1", "C"], "c1", "twice"),
                                   (["C", "GATE:G@c1:WW_A=1"], "c1", "GATE arm")):
            with self.subTest(specs=specs), self.assertRaisesRegex(wb.PlanError, msg):
                wb.parse_plan(specs, phases)

    def test_think_style_arm_warns_and_the_gate_pins_none(self):
        p = wb.parse_plan(["C", "T:WW_THINK_STYLE=terse", "C", "N:WW_THINK_STYLE=none", "C"])
        w = " | ".join(p["warnings"])
        self.assertIn("T: WW_THINK_STYLE=terse changes the rendered prompts", w)
        self.assertNotIn("N:", w)
        self.assertEqual(wb.IDENTITY_PINS, {"WW_THINK_STYLE": "none"})
        with tempfile.TemporaryDirectory() as t:
            text = wb.gate_script(Path(t) / "sess", [("GT", {"WW_THINK_STYLE": "terse"})], "img:x", str(wb.REPO))
        self.assertIn("WW_STEP_TIMING=1,WW_THINK_STYLE=none", text)
        self.assertIn("WW_THINK_STYLE=none,WW_THINK_STYLE=terse", text)  # the arm's own value comes after the pin

    def test_warnings_for_unbracketed_and_session_wide(self):
        p = wb.parse_plan(["X1:WW_A=1", "C", "X2:WW_STEP_TIMING=0"])
        w = " | ".join(p["warnings"])
        self.assertIn("X1: no control on one side", w)
        self.assertIn("X2: no control on one side", w)
        self.assertIn("session-wide", w)
        self.assertIn("first warm arm is not a control", w)

    def test_neighbours_skip_gate_arms(self):
        p = wb.parse_plan(["C", "X1:WW_A=1", "GATE:G:WW_A=2", "X2:WW_B=1", "C"])
        warm = [a for a in p["arms"] if not a["gate"]]
        self.assertEqual(wb.neighbours(warm, "X2"), ("C1", "C2"))
        self.assertEqual(wb.neighbours(warm, "C1"), (None, "C2"))

    def test_expected_flags_unset_equals_absent(self):
        boot = {"WW_A": "1", "WW_B": "attn,route"}
        exp = wb.expected_flags(boot, {"set": {"WW_A": "", "WW_C": "2"}})
        self.assertEqual(exp, {"WW_B": "attn,route", "WW_C": "2"})
        self.assertEqual(wb.flag_mismatches(exp, {"WW_A": "", "WW_B": "attn,route", "WW_C": "2"}), {})
        self.assertEqual(wb.flag_mismatches(exp, {"WW_B": "attn", "WW_C": "2"}),
                         {"WW_B": ("attn,route", "attn")})


class MetricsTests(unittest.TestCase):
    def test_delta_counters_nested_lists_and_gauges(self):
        before = {"batch_steps": 100, "peak_active": 6, "active": 0, "decode_arena": {"decode_expert_fills": 10,
                  "enabled": True}, "decode_arena_v2": {"arena_v2_hits": 5, "arena_v2_high_water": 9},
                  "meminfo_cache": {"real_by_reason": [1, 2]}, "hop_fusion_tp_wait_us": 1.5,
                  "decode_moe": {"path": "resident-wait"}, "runtime_flags_generation": 3,
                  "runtime_flags": {"generation": 3, "changed": {"WW_A": "1"}}}
        after = {"batch_steps": 160, "peak_active": 6, "active": 6, "decode_arena": {"decode_expert_fills": 25,
                 "enabled": True}, "decode_arena_v2": {"arena_v2_hits": 9, "arena_v2_high_water": 12},
                 "meminfo_cache": {"real_by_reason": [4, 2]}, "hop_fusion_tp_wait_us": 4.0, "new_counter": 7,
                 "decode_moe": {"path": "resident-wait"}, "runtime_flags_generation": 3,
                 "runtime_flags": {"generation": 3, "changed": {"WW_A": "1"}}}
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

    def test_phase_counters_keep_the_fast_attn_dispatch_split(self):
        # WW_FAST_ATTN_V3_MIN_ROWS A/B: the per-phase v2/v3 launch deltas are the dispatch gate.
        ps = wb.phase_summary("c1", self.coding([2.8], 1), {"batch_steps": 121, "fast_attn_v3_launches": 0,
                              "fast_attn_v2_launches": 4840}, "", 0, 1)
        self.assertEqual(ps["counters"]["fast_attn_v2_launches"], 4840)
        self.assertEqual(ps["counters"]["fast_attn_v3_launches"], 0)

    def test_needle_hashes_against_the_1214_reference(self):
        # the 1214 pack's needle outputs (session pack-1214, 2026-12-14; the 1017 r68c class was
        # e3b0c44298fc / 061524684184 and 4a6fdf5d7a52 / c7a81ed537b4)
        ok = [dict(depth=0.3, content_sha="8cc7e58933b4", reasoning_sha="435d90451b4e"),
              dict(depth=0.95, content_sha="4a6fdf5d7a52", reasoning_sha="99aebefcbe6c")]
        self.assertTrue(wb.phase_summary("needle", ok, {}, "", 0, 1)["hashes"]["ok"])
        r77 = [dict(depth=0.3, content_sha="8cc7e58933b4", reasoning_sha="bad6440fb197"), ok[1]]   # another output class
        h = wb.phase_summary("needle", r77, {}, "", 0, 1)["hashes"]
        self.assertEqual((h["ok"], h["good"], h["first_diff"]), (False, 1, 0.3))
        self.assertFalse(wb.phase_summary("needle", ok[:1], {}, "", 0, 1)["hashes"]["ok"])   # a missing depth fails
        self.assertEqual(wb.tool_cmd("needle", "http://h:1", "tools"), ["python3", "needle_hash.py", "--base", "http://h:1"])
        sys.path.insert(0, str(wb.REPO / "tools"))
        import needle_hash
        self.assertEqual(needle_hash.REFERENCE, wb.NEEDLE_REF)

    def test_turn1_reference_set(self):
        # WW_PREFIX_TURN_STEPS=1 boots check coding rows against A1_TURN1 (record mode while it is None)
        try:
            self.assertEqual(wb.select_refs({"WW_PREFIX_TURN_STEPS": "0"}), "flag-off")
            self.assertTrue(wb.phase_summary("c6", self.coding([12.0, 11.0], 6), {}, "", 0, 1)["hashes"]["ok"])
            self.assertEqual(wb.select_refs({"WW_PREFIX_TURN_STEPS": "1"}), "turn1")
            with patch.object(wb, "A1_TURN1", ["ffffffff"] * 6):
                wb.select_refs({"WW_PREFIX_TURN_STEPS": "1"})
                self.assertFalse(wb.phase_summary("c6", self.coding([12.0, 11.0], 6), {}, "", 0, 1)["hashes"]["ok"])
                self.assertTrue(wb.phase_summary("c1", self.coding([3.0, 2.9], 1, bad=None), {}, "", 0, 1)
                                ["hashes"]["ok"] is False)
        finally:
            wb.select_refs({})
        self.assertEqual(wb.REFS["set"], "flag-off")
        if wb.A1_TURN1 is not None:   # None = record mode
            # 5 of the 6 rows differ from A1 on both packs: on 1017 (session M) agents 1-5, on 1214 (sessions
            # pack-1214 and pack-1214-inv) agents 0 and 2-5 (agent 1 is unchanged).
            self.assertEqual(len(wb.A1_TURN1), 6)
            self.assertEqual(sum(a != b for a, b in zip(wb.A1_TURN1, wb.A1)), 5)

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

    def test_gate_unset_arms_are_left_out_and_small_wins_flagged(self):
        p = wb.parse_plan(["C", "X:WW_A=0", "C", "GATE:G:WW_B="])
        self.assertTrue(any("cannot unset" in w for w in p["warnings"]))

        def arm(name, control, c1):
            m = dict(c1_step_ms=c1, c6_forward_ms=None, c6_step_ms=None, k25_tok_s=None, clean_forward=False)
            return dict(name=name, control=control, ok=True, hashes_ok=True, metrics=m, generation=1)
        with tempfile.TemporaryDirectory() as d:
            o = Path(d)
            (o / "plan.json").write_text(json.dumps(p))
            (o / "arms.jsonl").write_text("".join(json.dumps(a) + "\n" for a in
                                                  (arm("C1", True, 20.0), arm("X", False, 19.9), arm("C2", True, 20.4))))
            text, summary = wb.report(o, wt=str(wb.REPO), image="img:test")
            self.assertEqual(summary["winners"], ["X"])
            self.assertFalse(summary["verdicts"]["X"]["beats_outside_spread"])   # -1.5 % vs a 2 % control spread
            self.assertIn("(within control spread)", text)
            self.assertIn("not in the cold gate", text)
            gs = (o / "gate_cmds.sh").read_text()
            self.assertIn("GX:gate,", gs)
            self.assertNotIn("GG:gate,", gs)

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


    def test_process_wide_fallback_is_a_fault(self):
        for line in ("2026-12-07T00:00:00Z hop fusion: disabled for the process (peer wait timeout)",
                     "2026-12-07T00:00:00Z decode graph: ... WW_DECODE_GRAPH disabled for this process"):
            b = types.SimpleNamespace(running=lambda: True, xid_count=lambda: 0, logs_since=lambda t, l=line: l)
            with self.subTest(line=line), self.assertRaisesRegex(wb.Fault, "process-wide fallback"):
                self.session(b).check_fault(0, 0, "x")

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
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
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

    def run_session(self, specs, out="s1", phases="c6,c1,25k", **opts):
        eng = MockEngine(self.d, **opts)
        try:
            o = self.d / out
            o.mkdir()
            (o / "plan.json").write_text(json.dumps(wb.parse_plan(specs, phases)))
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
            self.assertEqual(e.req("POST", "/admin/flags", {"set": {"WW_MOE_CACHE_GIB": "70"}})[0], 400)
            self.assertEqual(e.req("POST", "/admin/flags", {"set": {"WW_NOPE": "1"}})[0], 400)
            st, r = e.req("POST", "/admin/flags", {"set": {"WW_MOCK_SPEED": "abc"}})
            self.assertEqual(st, 400)
            self.assertEqual(e.flags()["generation"], 0)   # nothing applied
            with self.assertRaisesRegex(wb.ArmError, "rejected"):
                wb.apply_arm(e, {"name": "X", "set": {"WW_MOCK_SPEED": "abc"}}, e.flags()["flags"])
        finally:
            eng.close()

    def test_409_is_retried_after_drain(self):
        eng = MockEngine(self.d, conflict_once=True)
        try:
            e = wb.Engine(eng.base, KEY)
            drains = []
            rec = wb.apply_arm(e, {"name": "X", "set": {"WW_SPLIT_ARGMAX": "0"}}, e.flags()["flags"],
                               drain_fn=lambda: drains.append(1))
            self.assertEqual(drains, [1])
            self.assertEqual(rec["set"]["retries_409"], 1)
            self.assertEqual(rec["effective"]["WW_SPLIT_ARGMAX"], "0")
            self.assertEqual(rec["generation"], 2)
        finally:
            eng.close()

    def test_full_mock_session_and_report(self):
        specs = ["C", "X1:WW_MOCK_SPEED=0.9", "X2:WW_MOCK_SPEED=1.05", "C", "X3:WW_MOCK_BREAK_HASH=1",
                 "X4:WW_UPLOAD_STREAM=attn", "GATE:G:WW_FAST_ATTN_V2=0", "C"]
        rc, o, _ = self.run_session(specs, step_timing_metrics=True)
        self.assertEqual(rc, 0)
        arms = wb.jsonl(o / "arms.jsonl")
        self.assertEqual([a["name"] for a in arms], ["C1", "X1", "X2", "C2", "X3", "X4", "C3"])
        gens = [a["generation"] for a in arms]
        self.assertEqual(gens, sorted(gens))
        self.assertEqual(arms[5]["effective_changed"], {"WW_UPLOAD_STREAM": "attn"})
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
        self.assertIn("WW_MOCK_SPEED=0.9", gs)
        self.assertIn("GG:gate,", gs)
        self.assertIn("GC:gate,", gs)
        self.assertIn("GCC:gate,", gs)
        self.assertEqual(subprocess.run(["bash", "-n", str(o / "gate_cmds.sh")]).returncode, 0)
        # second session on the same prefix tier: the prime restores
        rc, o2, _ = self.run_session(["C", "X:WW_MOCK_SPEED=0.9", "C"], out="s2")
        self.assertEqual(rc, 0)
        self.assertTrue(json.loads((o2 / "session.json").read_text())["prime_result"]["restored"])

    def test_needle_phase_is_hash_checked(self):
        # r79: the 100k needle probe (output class of the prompt path) as an identity-only phase
        rc, o, _ = self.run_session(["C", "X1:WW_MOCK_BREAK_HASH=1", "C"], phases="c1,needle")
        self.assertEqual(rc, 0)
        arms = wb.jsonl(o / "arms.jsonl")
        self.assertTrue(arms[0]["phases"]["needle"]["hashes"]["ok"])
        self.assertEqual(arms[1]["phases"]["needle"]["hashes"]["first_diff"], 0.3)
        self.assertFalse(arms[1]["hashes_ok"])
        self.assertTrue(arms[2]["hashes_ok"])
        self.assertEqual(wb.report(o)[1]["verdicts"]["X1"]["verdict"], "invalid")

    def test_flip_on_a_held_engine(self):
        # warm_bracket.py flip: one arm's flips on a serving engine (HOLD=1 sessions), reset + set + verify
        eng = MockEngine(self.d)
        try:
            e = wb.Engine(eng.base, KEY)
            r = wb.flip(e, "S@plan1:WW_MOCK_SPEED=0.9", drain_fn=lambda: None)
            self.assertEqual((r["arm"], r["changed"]), ("S", {"WW_MOCK_SPEED": "0.9"}))
            self.assertEqual(e.flags()["flags"]["WW_MOCK_SPEED"], "0.9")
            r2 = wb.flip(e, "C", drain_fn=lambda: None)
            self.assertEqual(r2["changed"], {})
            self.assertGreater(r2["generation"], r["generation"])
            self.assertEqual(e.flags()["flags"]["WW_MOCK_SPEED"], mock_engine.BOOT["WW_MOCK_SPEED"])
            with self.assertRaisesRegex(wb.ArmError, "boot-only"):
                wb.flip(e, "X:WW_MOE_CACHE_GIB=70", drain_fn=lambda: None)
            with self.assertRaisesRegex(wb.PlanError, "GATE"):
                wb.flip(e, "GATE:G:WW_MOCK_SPEED=1", drain_fn=lambda: None)
        finally:
            eng.close()

    def test_arm_scoped_phases_run_only_their_phases(self):
        # runtime arm on the one-task planning identity fixture (README "Runtime arm vs boot arm")
        specs = ["C", "S3@plan1:WW_MOCK_SPEED=0.9", "C@plan1", "X:WW_MOCK_SPEED=0.95", "C", "B@plan1:WW_MOCK_BREAK_HASH=1",
                 "C@plan1"]
        rc, o, _ = self.run_session(specs, phases="c1,plan1")
        self.assertEqual(rc, 0)
        arms = {a["name"]: a for a in wb.jsonl(o / "arms.jsonl")}
        self.assertEqual(list(arms["S3"]["phases"]), ["plan1"])
        self.assertEqual(list(arms["C2"]["phases"]), ["plan1"])
        self.assertEqual(list(arms["X"]["phases"]), ["c1", "plan1"])
        self.assertTrue(arms["S3"]["phases"]["plan1"]["hashes"]["ok"])
        # plan1 is an identity fixture: a hash difference invalidates the arm (not only the phase)
        self.assertFalse(arms["B"]["hashes_ok"])
        _, summary = wb.report(o)
        v = summary["verdicts"]
        self.assertEqual(v["S3"]["verdict"], "beats both neighbouring controls")
        self.assertIsNone(v["S3"]["metrics"]["c1_step_ms"])
        self.assertEqual(v["B"]["verdict"], "invalid")
        meta = json.loads((o / "session.json").read_text())
        self.assertTrue(meta["prime_result"]["prime-plan1"]["hashes_ok"])

    def test_turn1_record_mode_session(self):
        # a WW_PREFIX_TURN_STEPS=1 boot with no stored turn1 references: the prime-coding pass becomes the reference
        def turn1(boot):
            wb.REFS.update(set="turn1", a1=None, ref25=None, recorded=[])
            return "turn1"
        try:
            with patch.object(wb, "select_refs", turn1):
                rc, o, _ = self.run_session(["C"], phases="c6,c1,25k")
            self.assertEqual(rc, 0)
            meta = json.loads((o / "session.json").read_text())
            self.assertEqual(meta["ref_set"], "turn1")
            self.assertEqual(meta["refs"]["a1"], wb.A1)          # the mock serves the flag-off rows
            self.assertEqual(meta["refs"]["recorded"], ["a1"])  # 25k matched REF25: not re-recorded
            self.assertEqual(meta["prime_result"]["prime-coding"]["equal_flag_off"], [True] * 6)
            rec = json.loads((o / "arms.jsonl").read_text().splitlines()[0])
            self.assertTrue(rec["hashes_ok"])
        finally:
            wb.select_refs({})

    def test_fault_stops_the_session(self):
        rc, o, _ = self.run_session(["C", "X1:WW_MOCK_FAULT=1", "C"])
        self.assertEqual(rc, 3)
        self.assertIn("fatal log line", (o / "FAULT").read_text())
        self.assertEqual([a["name"] for a in wb.jsonl(o / "arms.jsonl")], ["C1"])

    def test_non_switchable_flag_aborts_before_prime(self):
        rc, o, _ = self.run_session(["C", "X1:WW_MOE_CACHE_GIB=70", "C"])
        self.assertEqual(rc, 4)
        self.assertIn("not switchable", (o / "ARM-ERROR").read_text())
        self.assertFalse((o / "prime.jsonl").exists())


class ScriptTests(unittest.TestCase):
    def test_bash_syntax_and_dry_run(self):
        sh = HARNESS / "warm_bracket.sh"
        self.assertEqual(subprocess.run(["bash", "-n", str(sh)]).returncode, 0)
        # a dry run sends nothing; WW_PORT names the default URL it prints (else the sandbox's stub URL)
        env = {k: v for k, v in os.environ.items() if k != "SHELLOPTS"} | {"WW_IMAGE": "img:test", "WW_PORT": "8001"}
        r = subprocess.run(["bash", str(sh), "--dry-run", "C", "X:WW_A=1", "C"], capture_output=True, text=True,
                           env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('-d \'{"set": {"WW_A": "1"}}\' http://127.0.0.1:8001/admin/flags', r.stdout)
        self.assertIn("/admin/flags/reset", r.stdout)
        self.assertIn('${AUTH_HDR:+-H @"$AUTH_HDR"}', r.stdout)
        self.assertNotIn('Bearer $', r.stdout)
        bad = subprocess.run(["bash", str(sh), "--dry-run", "X:WW_A=1"], capture_output=True, text=True, env=env)
        self.assertEqual(bad.returncode, 2)


# Fake docker / nvidia-smi / journalctl / restore command for the REAL path of warm_bracket.sh: records every call
# and keeps container state as files, so the safety logic (refusal, trap, restore, signals) runs without a GPU.
DOCKER_STUB = r"""#!/bin/bash
S=$STUB_DIR; echo "docker $*" >> $S/calls
name() { for a in "$@"; do case $a in name=*) n=${a#name=^}; echo ${n%\$};; esac; done; }
case $1 in
image) if [ "$3" = -f ]; then [ -e $S/legacy_image ] || echo WW_; exit 0; fi  # io.whitewhale.env-prefix label
       [ "$3" = --format ] || [ "$4" = --format ] && echo sha256:0123456789abcdef0123456789abcdef; exit 0;;
ps) n=$(name "$@"); if [ -n "$n" ]; then [ -e $S/run.$n ] && echo id$n; else ls $S | sed -n 's/^run\.//p'; fi; exit 0;;
stop) rm -f $S/run.$4; exit 0;;
rm) exit 0;;
compose) case " $* " in *" down "*) rm -f $S/run.white-whale-bench;;
         *" up "*) [ -e $S/compose_fail ] && exit 1; touch $S/run.white-whale-bench;; esac; exit 0;;
logs) if [ -e $S/serving ]; then echo serving; rm -f $S/run.white-whale-bench; fi; exit 0;;
inspect) n=${@: -1}; [ -e $S/run.$n ] && echo "running|img:prod||sha256:0"; exit 0;;  # tools/ww status
*) exit 0;;
esac
"""


class RealPathSafetyTests(unittest.TestCase):
    """warm_bracket.sh real path against stubs: refusal, trap ordering, restore on every exit, no key in output."""
    SECRET = "stub-secret-not-a-key-0123456789"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = self.d = Path(self.tmp.name)
        (d / "bin").mkdir()
        (d / "state").mkdir()
        for name, body in (("docker", DOCKER_STUB), ("nvidia-smi", "#!/bin/bash\nexit 0\n"),
                           ("journalctl", "#!/bin/bash\nexit 0\n"),
                           ("restore", "#!/bin/bash\ntouch $STUB_DIR/restored $STUB_DIR/run.white-whale\n")):
            f = d / "bin" / name
            f.write_text(body)
            f.chmod(0o755)
        # production checkout (WW_PROD_REPO): its compose.yml and tools/ww, no deploy/.env (not the production host
        # unless a test writes one), so the restore rule does not depend on where the suite runs
        prod = self.prod = d / "prod"
        prod.mkdir()
        shutil.copy(REPO / "compose.yml", prod / "compose.yml")
        (prod / "tools").symlink_to(REPO / "tools")
        (d / "models.env").write_text(f"LITELLM_MASTER_KEY={self.SECRET}\n")
        self.env = {k: v for k, v in os.environ.items() if k not in ("SHELLOPTS", "API_KEY")} | {
            "PATH": f"{d / 'bin'}:{os.environ['PATH']}", "STUB_DIR": str(d / "state"),
            "WW_IMAGE": "img:stub", "WW_ENV_FILE": str(d / "models.env"), "WW_BENCH_OUT": str(d / "out"),
            "PREFIX_ROOT": str(d / "tiers"), "WW_GPU_LOCK": str(d / "gpu.lock"), "WW_RESTORE_CMD": str(d / "bin" / "restore"),
            "WW_BASE": "http://127.0.0.1:9", "WATCHDOG": "0", "WW_PROD_REPO": str(prod)}
        # sandbox: tools/ww down / status run against the fake docker above and a private WW_PROD_REPO, so the second
        # belt (WW_TEST_SANDBOX=1 refuses ww down) is off; markers and locks stay private
        for k in ("NO_RESTORE", "STOP_PRODUCTION", "RESTORE", "WW_SESSION_DIR", "WW_TEST_SANDBOX"):
            self.env.pop(k, None)

    def tearDown(self):
        self.tmp.cleanup()

    def run_sh(self, extra=None, **kw):
        return subprocess.run(["bash", str(HARNESS / "warm_bracket.sh"), "C", "X:WW_FAST_ATTN_V2=0", "C"],
                              env=self.env | (extra or {}), capture_output=True, text=True, timeout=120, **kw)

    def state(self, name):
        return (self.d / "state" / name).exists()

    def calls(self):
        p = self.d / "state" / "calls"
        return p.read_text() if p.exists() else ""

    def assert_no_secret(self, r):
        self.assertNotIn(self.SECRET, r.stdout + r.stderr)
        for f in (self.d / "out").rglob("*"):
            if f.is_file() and not f.name.endswith(".gz"):
                self.assertNotIn(self.SECRET, f.read_text(errors="replace"), f)

    def test_trap_is_installed_before_the_first_destructive_docker_call(self):
        lines = (HARNESS / "warm_bracket.sh").read_text().splitlines()
        first = lambda pat: next(i for i, l in enumerate(lines) if pat in l and not l.lstrip().startswith("#"))
        trap = first("trap on_exit EXIT")
        for pat in ("stop_production", "compose down --timeout 240", "compose up --no-build"):
            self.assertLess(trap, first(pat), pat)
        self.assertNotRegex("\n".join(lines), r"\bp(kill|grep) -f|set -x|bash -x|set -e\b")

    def test_refuses_while_production_is_up(self):
        (self.d / "state" / "run.white-whale").touch()
        r = self.run_sh()
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("STOP_PRODUCTION=1", r.stderr)
        self.assertNotIn("docker stop", self.calls())
        self.assertNotIn("compose", self.calls())
        self.assertFalse(self.state("restored"))

    def test_the_pre_rename_production_container_counts_and_is_stopped(self):
        # rename note, stage 2: until the host switched, production still runs as dsv41-flash-rust
        (self.d / "state" / "run.dsv41-flash-rust").touch()
        r = self.run_sh()
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("STOP_PRODUCTION=1", r.stderr)
        (self.d / "state" / "compose_fail").touch()
        r = self.run_sh({"STOP_PRODUCTION": "1"})
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("docker stop -t 240 dsv41-flash-rust", self.calls())
        self.assertRegex(self.calls(), r"docker compose -p models .* down --timeout 240\n")  # tools/ww down
        self.assertNotIn("docker stop -t 240 white-whale-bench", self.calls())
        self.assertTrue(self.state("restored"))

    def test_refuses_an_image_from_before_the_ww_env_prefix(self):
        (self.d / "state" / "legacy_image").touch()
        r = self.run_sh({"STOP_PRODUCTION": "1"})
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("predates the WW_* env prefix", r.stderr)
        self.assertNotIn("docker stop", self.calls())
        self.assertNotIn("compose", self.calls())

    def test_refuses_when_the_gpu_lock_is_held(self):
        # held by an unrelated process (a sibling of the bracket, not an ancestor: a holder among the bracket's
        # ancestors would count as the session's own lock, ops review pass 7 V1)
        holder = subprocess.Popen(["bash", "-c", 'exec 9>>"$1"; flock 9; echo held; exec sleep 120', "_",
                                   str(self.d / "gpu.lock")], stdout=subprocess.PIPE, text=True)
        self.addCleanup(holder.wait)
        self.addCleanup(holder.kill)
        self.assertEqual(holder.stdout.readline().strip(), "held")
        r = self.run_sh({"STOP_PRODUCTION": "1"})
        self.assertEqual(r.returncode, 75)   # lib.sh gpu_lock_take (ops review pass 6, U1 / U2)
        self.assertIn("one GPU job at a time", r.stderr)
        self.assertIn(f"held by pid {holder.pid} (sleep)", r.stderr)
        self.assertNotIn("docker stop", self.calls())
        self.assertNotIn("compose", self.calls())

    def test_an_inherited_gpu_lock_counts_as_held(self):
        # ops review pass 6, U2: a session that holds the lock passes its descriptor down; the bracket proceeds
        import fcntl
        (self.d / "state" / "run.white-whale").touch()
        (self.d / "state" / "compose_fail").touch()
        with open(self.d / "gpu.lock", "a") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            r = self.run_sh({"STOP_PRODUCTION": "1", "WW_GPU_LOCK_FD": str(fh.fileno())}, pass_fds=[fh.fileno()])
        self.assertEqual(r.returncode, 2, r.stderr)   # the stub's failing boot, past the lock
        self.assertNotIn("one GPU job at a time", r.stderr)
        self.assertIn(" up ", self.calls())
        self.assertTrue(self.state("restored"))

    def test_boot_failure_restores_production(self):
        (self.d / "state" / "run.white-whale").touch()
        (self.d / "state" / "compose_fail").touch()
        r = self.run_sh({"STOP_PRODUCTION": "1"})
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("docker stop -t 240 white-whale", self.calls())
        self.assertTrue(self.state("restored"))
        self.assertEqual((self.d / "out" / "DONE").read_text().strip(), "2")
        self.assert_no_secret(r)

    def test_engine_fault_restores_production_and_keeps_the_key_out_of_output(self):
        (self.d / "state" / "run.white-whale").touch()
        (self.d / "state" / "serving").touch()
        r = self.run_sh({"STOP_PRODUCTION": "1"})
        self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
        self.assertIn("engine unreachable", (self.d / "out" / "FAULT").read_text())
        self.assertTrue(self.state("restored"))
        self.assertEqual((self.d / "out" / "DONE").read_text().strip(), "3")
        self.assertIn("xid_before=0", (self.d / "out" / "session.meta").read_text())
        self.assert_no_secret(r)

    def test_ctrl_c_during_boot_restores_production(self):
        import signal
        import time
        (self.d / "state" / "run.white-whale").touch()
        p = subprocess.Popen(["bash", str(HARNESS / "warm_bracket.sh"), "C", "X:WW_FAST_ATTN_V2=0", "C"],
                             env=self.env | {"STOP_PRODUCTION": "1"}, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             text=True, start_new_session=True)
        deadline = time.monotonic() + 60
        while " up " not in self.calls() and time.monotonic() < deadline:
            time.sleep(0.1)
        time.sleep(0.3)
        os.killpg(p.pid, signal.SIGINT)
        p.communicate(timeout=60)
        self.assertEqual(p.returncode, 130)
        self.assertTrue(self.state("restored"))
        self.assertEqual((self.d / "out" / "DONE").read_text().strip(), "130")

    # Restore rule (lib.sh restore_at_exit): at the end of every run production is restored when it is down on the
    # production host (deploy/.env, STOP_PRODUCTION=1, or a production stop earlier in the session), whatever its
    # state at the run's start; NO_RESTORE=1 never restores. Every run ends with `production: up|DOWN`.
    def restore_log(self, out="out"):
        p = self.d / out / "restore.log"
        return p.read_text() if p.exists() else ""

    def last_line(self, r):
        return r.stdout.strip().splitlines()[-1]

    def test_production_up_at_start_is_restored(self):
        (self.d / "state" / "run.white-whale").touch()
        (self.d / "state" / "compose_fail").touch()
        r = self.run_sh({"STOP_PRODUCTION": "1"})
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertTrue(self.state("restored"))
        self.assertIn("restoring: started with STOP_PRODUCTION=1", self.restore_log())
        self.assertIn("restore outcome: production running", self.restore_log())
        self.assertIn("stopped white-whale", (self.d / "out" / "production-stopped").read_text())
        self.assertRegex(self.calls(), r"docker inspect -f \{\{\.State\.Status\}\}.* white-whale\n")  # tools/ww status
        self.assertEqual(self.last_line(r), "production: up")

    def test_production_stopped_by_an_earlier_boot_of_the_session_is_restored(self):
        # session T: boot 1 stops production under NO_RESTORE=1; boot 2 starts with production already down
        session = str(self.d / "session")
        (self.d / "state" / "run.white-whale").touch()
        (self.d / "state" / "compose_fail").touch()
        r = self.run_sh({"STOP_PRODUCTION": "1", "NO_RESTORE": "1", "WW_SESSION_DIR": session,
                         "WW_BENCH_OUT": str(self.d / "boot1")})
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertFalse(self.state("restored"))
        self.assertIn("not restored: NO_RESTORE=1", self.restore_log("boot1"))
        self.assertEqual(self.last_line(r), "production: DOWN")
        self.assertTrue((self.d / "session" / "production-stopped").exists())
        r = self.run_sh({"WW_SESSION_DIR": session, "WW_BENCH_OUT": str(self.d / "boot2")})
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertTrue(self.state("restored"))
        self.assertIn("restoring: production was stopped earlier in this session", self.restore_log("boot2"))
        self.assertEqual(self.last_line(r), "production: up")

    def test_down_at_start_on_the_production_host_is_restored(self):
        (self.prod / "deploy").mkdir()
        (self.prod / "deploy" / ".env").write_text("")
        (self.d / "state" / "compose_fail").touch()
        r = self.run_sh()
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertTrue(self.state("restored"))
        self.assertIn("restoring: production host", self.restore_log())
        self.assertEqual(self.last_line(r), "production: up")

    def test_no_restore_is_never_overridden_by_the_host_rule(self):
        (self.prod / "deploy").mkdir()
        (self.prod / "deploy" / ".env").write_text("")
        (self.d / "state" / "run.white-whale").touch()
        (self.d / "state" / "compose_fail").touch()
        r = self.run_sh({"STOP_PRODUCTION": "1", "NO_RESTORE": "1"})
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertFalse(self.state("restored"))
        self.assertIn("not restored: NO_RESTORE=1", self.restore_log())
        self.assertEqual(self.last_line(r), "production: DOWN")

    def test_not_restored_off_the_production_host_without_a_stop(self):
        (self.d / "state" / "compose_fail").touch()
        r = self.run_sh()
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertFalse(self.state("restored"))
        self.assertIn("not restored: not the production host", self.restore_log())
        self.assertEqual(self.last_line(r), "production: DOWN")

    def test_old_per_image_tiers_are_pruned(self):
        tiers = self.d / "tiers"
        for i, n in enumerate(("aaaaaaaaaaaaaaaa", "bbbbbbbbbbbbbbbb", "cccccccccccccccc", "not-a-tier")):
            (tiers / n).mkdir(parents=True)
            os.utime(tiers / n, (1_000_000 + i, 1_000_000 + i))
        (self.d / "state" / "compose_fail").touch()
        self.run_sh({"PREFIX_KEEP": "2"})
        left = sorted(x.name for x in tiers.iterdir())
        self.assertEqual(left, ["0123456789abcdef", "cccccccccccccccc", "not-a-tier"])


if __name__ == "__main__":
    unittest.main()
