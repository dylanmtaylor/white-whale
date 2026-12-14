"""Prefix-grid bracket driver (benchmarks/harness/prefix_grid.py + prefix_grid.sh) and the grid prediction in
tools/app_build.py: restore candidates, predicted restores, per-request comparison and identity, verdicts, the report,
and an end-to-end pass against the in-process fake OpenAI server of tests/test_app_build.py. CPU only."""
import _sandbox  # noqa: F401,I001  (first import: the test sandbox, tests/_sandbox.py)
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "benchmarks" / "harness"
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(HARNESS))
sys.path.insert(0, str(ROOT / "tests"))
import app_build as ab  # noqa: E402  # type: ignore[import-not-found]
import prefix_grid as pg  # noqa: E402  # type: ignore[import-not-found]
from test_app_build import KEY, FakeServer, stamp  # noqa: E402

C12, C8 = 12288, 8192


class GridPredictionTests(unittest.TestCase):
    """app_build.restore_points / predicted_restore(grid=True) against src/model.rs `restore_points()` (the rule:
    checkpoints() plus the GRID_CANDIDATES chunk multiples right below last_compute, >= one chunk)."""

    def test_restore_points_at_chunk_12288(self):
        cases = {
            10_000: ([9984], [9984]),
            30_000: ([12288, 24576, 29952], [12288, 24576, 29952]),
            50_000: ([12288, 24576, 49152, 49984], [12288, 24576, 36864, 49152, 49984]),
            61_441: ([12288, 24576, 49152, 61440], [12288, 24576, 36864, 49152, 61440]),
            98_304: ([12288, 24576, 49152, 86016, 98240],
                     [12288, 24576, 36864, 49152, 61440, 73728, 86016, 98240]),
        }
        for prompt, (legacy, grid) in cases.items():
            self.assertEqual(ab.restore_points(prompt, C12), legacy, prompt)
            self.assertEqual(ab.checkpoints(prompt, C12), legacy, prompt)
            self.assertEqual(ab.restore_points(prompt, C12, grid=True), grid, prompt)

    def test_restore_points_at_chunk_8192(self):
        cases = {
            10_000: ([8192, 9984], [8192, 9984]),
            30_000: ([8192, 16384, 24576, 29952], [8192, 16384, 24576, 29952]),
            50_000: ([8192, 16384, 32768, 49152, 49984], [8192, 16384, 24576, 32768, 40960, 49152, 49984]),
            61_441: ([8192, 16384, 32768, 57344, 61440],
                     [8192, 16384, 24576, 32768, 40960, 49152, 57344, 61440]),
            # 11 chunks: only the 8 multiples right below last_compute (24576 .. 81920) join
            98_304: ([8192, 16384, 32768, 65536, 90112, 98240],
                     [8192, 16384, 24576, 32768, 40960, 49152, 57344, 65536, 73728, 81920, 90112, 98240]),
        }
        for prompt, (legacy, grid) in cases.items():
            self.assertEqual(ab.restore_points(prompt, C8), legacy, prompt)
            self.assertEqual(ab.restore_points(prompt, C8, grid=True), grid, prompt)

    def test_matches_the_rust_example_lengths(self):
        # src/model.rs prefix_grid_restore_points_at_example_lengths
        self.assertEqual(ab.restore_points(98_000, C12, True),
                         [12288, 24576, 36864, 49152, 61440, 73728, 86016, 97984])
        self.assertEqual(ab.restore_points(61_000, C8, True),
                         [8192, 16384, 24576, 32768, 40960, 49152, 57344, 60992])
        self.assertEqual(len(ab.restore_points(404_000, C12, True)), 15)
        self.assertEqual(len(ab.restore_points(404_000, C8, True)), 16)
        for chunk in (C8, C12):
            for prompt in range(7, 64 * 8191, 8191):
                extra = set(ab.restore_points(prompt, chunk, True)) - set(ab.checkpoints(prompt, chunk))
                self.assertLessEqual(len(extra), ab.GRID_CANDIDATES, prompt)

    def test_predicted_restore_for_a_turn_crossing_a_chunk_boundary(self):
        # src/model.rs prefix_grid_rows_saved_for_a_turn_crossing_a_chunk_boundary
        for prev, nxt, legacy, grid in [(70_000, 90_000, 49152, 61440), (80_000, 98_000, 49152, 73728),
                                        (90_000, 100_000, 49152, 86016), (40_000, 50_000, 24576, 36864),
                                        (63_000, 70_000, 61440, 61440), (8_000, 11_000, 0, 0)]:
            stored = [(prev, prev)]
            self.assertEqual((ab.predicted_restore(nxt, stored, C12), ab.predicted_restore(nxt, stored, C12, True)),
                             (legacy, grid), f"{prev} -> {nxt}")
        # only the shared part of another task's prompt counts, grid or not
        self.assertEqual(ab.predicted_restore(90_000, [(70_000, 41_000)], C12, True), 24576)

    def test_same_block_idle_point(self):
        # a ~20.6k turn whose tool result is under 64 tokens: the grid idle replay stores 12,288 and the turn's last
        # 64-token block 20,544, which the next prompt (same block) restores as its last_prefix
        turn_end = 20_600
        last = (turn_end - 1) // ab.PREFIX_BLOCK * ab.PREFIX_BLOCK
        self.assertEqual(ab.idle_grid_points(0, last, C12), [12288, 20544])
        self.assertEqual(ab.idle_grid_points(12288, last, C12), [20544])
        self.assertEqual(ab.idle_grid_points(9984, last, C12), [])        # start off the grid: no idle work
        self.assertEqual(ab.idle_grid_points(0, 9984, C12), [9984])       # under one chunk: to the last block
        for nxt in (turn_end + 1, last + 64):
            stored = set(ab.idle_grid_points(0, last, C12))
            best = max(p for p in ab.restore_points(nxt, C12, True) if p in stored)
            self.assertEqual((best, ab.restore_kind(best, nxt, C12)), (20544, "last_prefix"))

    def test_restore_kind(self):
        # src/model.rs prefix_grid_classifies_restore_points
        self.assertEqual(ab.restore_kind(61_440, 98_000, C12), "grid")
        self.assertEqual(ab.restore_kind(49_152, 98_000, C12), "pow2")
        self.assertEqual(ab.restore_kind(86_016, 98_000, C12), "last_compute")
        self.assertEqual(ab.restore_kind(97_984, 98_000, C12), "last_prefix")
        self.assertEqual(ab.restore_kind(98_304, 100_000, C12), "last_compute")
        self.assertEqual(ab.restore_kind(0, 98_000, C12), "none")

    def test_grid_log_lines_attach_to_the_admitting_request(self):
        t = 1_800_000_000.0
        log = "\n".join([f"{stamp(t + 0.1)} prefix tier=disk tokens=61440",
                         f"{stamp(t + 0.1)} prefix grid restore=grid tokens=61440 prompt=70000 rows_saved=12288",
                         f"{stamp(t + 5.0)} prefix grid restore=last_prefix tokens=20544 prompt=20600 rows_saved=0 idle"])
        self.assertEqual(len(ab.grid_lines(log)), 2)
        rec = dict(task="rust-cli", project="ledger-cli",
                   rows=[dict(began=t, ttft_s=0.5), dict(began=t + 4.9, ttft_s=0.3)])
        ab.attach_prefix([rec], log)
        self.assertEqual(rec["rows"][0]["grid_line"],
                         dict(kind="grid", tokens=61440, prompt=70000, rows_saved=12288))
        self.assertIsNone(rec["rows"][1]["grid_line"])        # idle-replay lines are never a request's
        self.assertEqual(ab.grid_delta({"prefix_grid": {"active": True, "restores_grid": 1}},
                                       {"prefix_grid": {"active": True, "restores_grid": 4}}), {"restores_grid": 3})
        self.assertIsNone(ab.grid_delta({}, {"prefix_grid": {}}))


# ------------------------------------------------------------------------------------- synthetic arms
def row(key, prompt, restored, ttft, sha, pl, pgr, kind=None, saved=None):
    task, rest = key.split("/")
    turn, req = (int(x) for x in rest.split("."))
    return dict(key=key, task=task, project=task, index=0, turn=turn, request=req, prompt=prompt, restored=restored,
                kind=kind or ab.restore_kind(restored, prompt), kind_source="log" if kind else "tokens",
                rows_saved=saved, log_tokens=None, ttft_s=ttft, sha256=sha, pred_legacy=pl, pred_grid=pgr,
                crossing=pgr > pl, output_tokens=100, finish="tool_calls")


def arm(name, rows, xb=5, xa=5, fatal=0, active=None, errors=()):
    return dict(name=name, meta=dict(env=f"WW_PREFIX_GRID={int(name[0] != 'L')}", xid_before=str(xb),
                                     xid_after=str(xa), boot_s="88", app_s="900", rc="0"),
                rows=rows, summary=None, errors=list(errors), regime="first-pass",
                grid_active=active if active is not None else name[0] != "L",
                prefix_grid={"restores_grid": 2, "rows_saved": 24576} if name[0] != "L" else None, fatal=fatal)


def fixture(g_ttft=1.0, l_ttft=2.0, hashes=None):
    """Four arms over three requests of one task: t/0.0 not crossing (45k, both restore 36864), t/0.1 crossing (70k:
    legacy 49152 vs grid 61440), t/1.0 crossing (90k: 49152 vs 86016)."""
    hashes = hashes or {}
    out = {}
    for name in ("L1", "G1", "G2", "L2"):
        g = name[0] == "G"
        out[name] = arm(name, [
            row("t/0.0", 45_000, 36_864, 0.8, hashes.get((name, "t/0.0"), "a"), 36_864, 36_864),
            row("t/0.1", 70_000, 61_440 if g else 49_152, g_ttft if g else l_ttft,
                hashes.get((name, "t/0.1"), "b"), 49_152, 61_440, kind="grid" if g else None,
                saved=12_288 if g else None),
            row("t/1.0", 90_000, 86_016 if g else 49_152, g_ttft if g else l_ttft + 1,
                hashes.get((name, "t/1.0"), "c"), 49_152, 86_016, kind="grid" if g else None,
                saved=36_864 if g else None)])
    return out


def cold_rec(key, sha, restored=0, arm_="K1"):
    return dict(arm=arm_, mode="grid", key=key, sha256=sha, restored=restored, prompt=70_000, prompt_expected=70_000,
                pred_legacy=49_152, pred_grid=61_440, meta=dict(xid_before="5", xid_after="5"), fatal=0)


GUARD_OK = {"guard-G": dict(dir="guard-G", rc="0", prime_ok=True, hashes_ok=True, ok=True, c1_tok_s=250.0,
                            c1_step_ms=4.0, k25_tok_s=500.0, xid=0)}


class ComparisonTests(unittest.TestCase):
    def test_compare_table_and_totals(self):
        c = pg.compare(fixture())
        self.assertEqual(c["crossing"], ["t/0.1", "t/1.0"])
        r1 = c["rows"][1]
        self.assertEqual((r1["legacy_restore"], r1["grid_restore"], r1["grid_kind"], r1["rows_saved"]),
                         ([49152, 49152], [61440, 61440], ["grid", "grid"], [12288, 12288]))
        self.assertEqual((r1["ttft_l"], r1["ttft_g"], r1["delta"]), (2.0, 1.0, -1.0))
        t = c["totals"]
        self.assertEqual((t["L1"]["ttft_crossing_mean"], t["G1"]["ttft_crossing_mean"]), (2.5, 1.0))
        self.assertEqual((t["G1"]["ttft_noncrossing_mean"], t["G1"]["restores_grid"], t["G1"]["rows_saved"]),
                         (0.8, 2, 49_152))
        self.assertEqual(t["L1"]["computed_sum"], (45_000 - 36_864) + (70_000 - 49_152) + (90_000 - 49_152))

    def test_identity_same_diff_downstream_missing_and_cold(self):
        arms = fixture()
        ok = pg.identity(arms, [cold_rec("t/0.1", "b")])
        self.assertTrue(ok["ok"])
        self.assertEqual(ok["groups"]["main"]["ref"], "L1")
        self.assertEqual(ok["cold"][0]["status"], "same")
        # G2 differs at t/0.1: that request is the first difference, t/1.0 follows a different conversation
        bad = pg.identity(fixture(hashes={("G2", "t/0.1"): "X", ("G2", "t/1.0"): "Y"}), [cold_rec("t/0.1", "b")])
        main = bad["groups"]["main"]
        self.assertEqual(main["first_diffs"], [dict(key="t/0.1", arm="G2", ref="L1")])
        self.assertEqual([t["status"].get("G2") for t in main["table"]], ["same", "diff", "downstream"])
        self.assertFalse(bad["ok"])
        # the cold re-send differs from the restored runs
        cold = pg.identity(arms, [cold_rec("t/0.1", "Z")])
        self.assertEqual((cold["cold"][0]["status"], cold["diffs"]), ("diff", 1))
        # a cold boot that restored something is not a cold check
        warm = pg.identity(arms, [cold_rec("t/0.1", "b", restored=36_864)])
        self.assertEqual(warm["cold"][0]["status"], "not cold")
        self.assertFalse(warm["cold_ok"])
        # a missing hash in a compared arm
        arms["L2"]["rows"][2]["sha256"] = None
        self.assertEqual(pg.identity(arms, [cold_rec("t/0.1", "b")])["missing"], 1)
        # I1 is held to the main reference; S1 to S0
        arms = fixture()
        arms["I1"] = arm("I1", [dict(r, sha256="Q" if r["key"] == "t/1.0" else r["sha256"]) for r in arms["G1"]["rows"]])
        arms["S0"] = arm("S0", [row("s/0.0", 20_000, 0, 0.5, "s", 0, 0)])
        arms["S1"] = arm("S1", [row("s/0.0", 20_000, 20_544 - 64, 0.2, "s", 0, 0)])
        res = pg.identity(arms, [cold_rec("t/0.1", "b")])
        self.assertEqual(res["groups"]["main"]["first_diffs"], [dict(key="t/1.0", arm="I1", ref="L1")])
        self.assertTrue(res["groups"]["short"]["ok"])

    def test_select_cold_prefers_confirmed_grid_restores_one_per_task(self):
        rows = [row("a/0.1", 70_000, 61_440, 1, "h1", 49_152, 61_440, kind="grid"),
                row("a/1.0", 90_000, 86_016, 1, "h2", 49_152, 86_016, kind="grid"),
                row("b/0.1", 98_000, 49_152, 1, "h3", 49_152, 73_728),            # predicted, not confirmed
                row("c/0.0", 45_000, 36_864, 1, "h4", 36_864, 36_864)]            # not crossing
        for r, p in zip(rows, ("a", "a", "b", "c")):
            r["project"] = p
        sel = pg.select_cold(rows, 3)
        self.assertEqual([s["key"] for s in sel], ["a/1.0", "b/0.1", "a/0.1"])
        self.assertEqual(sel[0]["pred_grid"] - sel[0]["pred_legacy"], 36_864)
        self.assertEqual(pg.select_cold(rows, 1)[0]["key"], "a/1.0")
        self.assertEqual(pg.select_cold(rows[3:], 3), [])

    def test_request_messages(self):
        msgs = [{"role": "system"}, {"role": "user"}, {"role": "assistant", "n": 0}, {"role": "tool"},
                {"role": "assistant", "n": 1}, {"role": "user"}, {"role": "assistant", "n": 2}]
        self.assertEqual(len(pg.request_messages(msgs, 0)), 2)
        self.assertEqual(pg.request_messages(msgs, 1)[-1], {"role": "tool"})
        self.assertEqual(len(pg.request_messages(msgs, 2)), 6)
        with self.assertRaises(ValueError):
            pg.request_messages(msgs, 3)

    def test_request_messages_skips_the_session_history(self):
        # session C/D bug: the v2 transcript starts with the frozen history, whose assistant messages were counted
        hist = [{"role": "user", "content": "old"}, {"role": "assistant", "n": "h0"}, {"role": "tool"},
                {"role": "assistant", "n": "h1"}]
        first = {"role": "user", "content": "Next task, a new project in /work/projects/demo. Build it"}
        msgs = [{"role": "system"}, *hist, first, {"role": "assistant", "n": 0}, {"role": "tool"},
                {"role": "assistant", "n": 1}]
        self.assertEqual(pg.request_messages(msgs, 0, "demo")[-1], first)
        self.assertEqual(len(pg.request_messages(msgs, 1, "demo")), 8)
        self.assertEqual(len(pg.request_messages(msgs, 0, "other")), 2)  # no mark: count from 0


class VerdictTests(unittest.TestCase):
    def v(self, arms, cold=None, guards=None):
        cold = [cold_rec("t/0.1", "b")] if cold is None else cold
        return pg.verdict(arms, pg.identity(arms, cold), pg.compare(arms), GUARD_OK if guards is None else guards)

    def test_promote(self):
        v = self.v(fixture())
        self.assertEqual(v["verdict"], "promote", v)
        self.assertEqual(v["crossing_gain_s"], 1.5)

    def test_reject_on_any_hash_difference(self):
        self.assertEqual(self.v(fixture(hashes={("L2", "t/0.0"): "x"}))["verdict"], "reject")
        self.assertEqual(self.v(fixture(), cold=[cold_rec("t/0.1", "other")])["verdict"], "reject")

    def test_stop_on_xid_or_fatal(self):
        arms = fixture()
        arms["G2"] = dict(arms["G2"], meta=dict(arms["G2"]["meta"], xid_after="6"))
        self.assertEqual(self.v(arms)["verdict"], "stop")
        arms = fixture()
        arms["L1"]["fatal"] = 1
        self.assertEqual(self.v(arms)["verdict"], "stop")

    def test_no_gain_and_regressions(self):
        self.assertEqual(self.v(fixture(g_ttft=2.6))["verdict"], "no-gain")
        arms = fixture()
        for r in arms["G1"]["rows"]:
            if r["key"] == "t/0.0":
                r["ttft_s"] = 0.9                                     # +12.5 % on the non-crossing request
        v = self.v(arms)
        self.assertEqual(v["verdict"], "no-gain")
        self.assertIn("non-crossing", v["reasons"][0])
        bad_guard = {"guard-G": dict(GUARD_OK["guard-G"], ok=False, hashes_ok=False)}
        self.assertEqual(self.v(fixture(), guards=bad_guard)["verdict"], "no-gain")
        both = dict(GUARD_OK, **{"guard-L": dict(GUARD_OK["guard-G"], dir="guard-L", c1_tok_s=280.0)})
        self.assertIn("c1_tok_s", self.v(fixture(), guards=both)["reasons"][0])

    def test_incomplete(self):
        arms = fixture()
        del arms["L2"]
        self.assertEqual(self.v(arms)["verdict"], "incomplete")
        self.assertEqual(self.v(fixture(), cold=[])["verdict"], "incomplete")
        self.assertEqual(self.v(fixture(), cold=[cold_rec("t/0.1", "b", restored=12288)])["verdict"], "incomplete")
        arms = fixture()
        arms["G1"]["grid_active"] = False
        self.assertIn("inert", self.v(arms)["reasons"][-1])
        self.assertEqual(self.v(fixture(), guards={})["verdict"], "no-gain")


class ReportTests(unittest.TestCase):
    def test_format_report(self):
        arms = fixture()
        cold = [cold_rec("t/0.1", "b")]
        ident, cmp = pg.identity(arms, cold), pg.compare(arms)
        s = dict(session=dict(start="2026-12-10T01:00:00", image="white-whale:test", arms="L1 G1 G2 L2"), chunk=C12,
                 arms={n: {k: v for k, v in a.items() if k != "rows"} for n, a in arms.items()}, identity=ident,
                 compare=cmp, guards=GUARD_OK, verdict=pg.verdict(arms, ident, cmp, GUARD_OK))
        md = pg.format_report(s)
        self.assertIn("**Verdict: promote** (crossing TTFT −1.50 s per request)", md)
        self.assertIn("| t/0.1 | 70000 | x | 49152 → 61440 | 49152 | 61440 (grid) | 12288 | 2.00 | 1.00 | -1.00 |", md)
        self.assertIn("| G1 | 3 | 2.80 | 2 | 1.00 | 0.80 | 2 | 49152 |", md)
        self.assertIn("main: reference L1, arms L1, G1, G2, L2: 0 differing, 0 missing of 3 requests", md)
        self.assertIn("| K1 (grid) | t/0.1 | 70000 | 0 | 49152 → 61440 | b | L1 =, G1 =, G2 =, L2 = | same |", md)
        self.assertIn("| guard-G | ok | ok | 250.0 | 4.00 | 500.0 | 0 |", md)
        self.assertIn("| G2 | `WW_PREFIX_GRID=1` | 88 | 900 | 5 → 5 | 0 | 0 |", md)
        s["guards"] = {}
        self.assertIn("No guard run.", pg.format_report(s))


class EndToEndTests(unittest.TestCase):
    """Two arms of real app_build output (fake server), select, the cold re-send and the report from the files."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)
        self.srv = FakeServer()
        self.env = patch.dict(os.environ, {"WW_API_KEY": KEY, "WW_BASE": self.srv.base})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.srv.close()
        self.tmp.cleanup()

    def run_arm(self, name):
        d = self.out / name
        d.mkdir()
        (d / "meta").write_text(f"env=WW_PREFIX_GRID={int(name[0] == 'G')}\nxid_before=0\nxid_after=0\nrc=0\n")
        buf = io.StringIO()
        with patch.object(ab, "SLEEP", lambda s: None), contextlib.redirect_stdout(buf), \
                contextlib.redirect_stderr(io.StringIO()):
            ab.main(["--base", self.srv.base, "--history", "0", "--tasks", "fastapi-todo", "--requests-per-turn", "2",
                     "--transcripts", str(d / "transcripts")])
        (d / "app.jsonl").write_text(buf.getvalue())
        return pg.load_arm(self.out, name)

    def test_files_to_report(self):
        g1 = self.run_arm("G1")
        self.run_arm("L1")
        r0 = g1["rows"][0]
        self.assertEqual(len(r0["sha256"]), 64)
        self.assertIn("pred_grid", r0)
        # the fake server's prompts are tiny (no crossing): select finds nothing and says so
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(pg.main(["select", "--out", str(self.out)]), 3)
        # force one selection and re-send it as a "cold" request: the fake server always reports a restore
        sel = dict(source="G1", settings=g1["summary"]["settings"], requests=[dict(
            key=r0["key"], task=r0["task"], project=r0["project"], index=1, prompt=g1["rows"][1]["prompt"],
            pred_legacy=0, pred_grid=0, kind="none", sha256=g1["rows"][1]["sha256"])])
        (self.out / "select.json").write_text(json.dumps(sel))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(pg.main(["cold", "--out", str(self.out), "--index", "0", "--arm", "K1",
                                      "--base", self.srv.base]), 0)
        cold = json.loads((self.out / "K1" / "cold.json").read_text())
        # the cold body is the original request's body: same messages, same output hash
        self.assertEqual(cold["sha256"], g1["rows"][1]["sha256"])
        self.assertEqual(self.srv.bodies[-1]["messages"], self.srv.bodies[1]["messages"])
        self.assertEqual(cold["prompt"], cold["prompt_expected"])
        (self.out / "K1" / "meta").write_text("xid_before=0\nxid_after=0\nrc=0\n")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(pg.main(["report", "--out", str(self.out)]), 0)
        s = json.loads((self.out / "summary.json").read_text())
        self.assertEqual(s["identity"]["cold"][0]["status"], "not cold")       # fake server restored tokens
        self.assertTrue(s["identity"]["groups"]["main"]["ok"])
        self.assertEqual(s["verdict"]["verdict"], "incomplete")
        self.assertIn("Prefix-grid bracket", (self.out / "report.md").read_text())

    def test_scan_counts_fatal_lines(self):
        log = self.out / "server.log"
        log.write_text("serving\nCUDA error 700 at step 3\nok\n")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            pg.main(["scan", str(log)])
        self.assertEqual(buf.getvalue().strip(), "1")


class ShellTests(unittest.TestCase):
    def sh(self, *args, **env):
        # the sandbox environment (tests/_sandbox.py): the deny stubs first on PATH, private locks and markers, a
        # scratch WW_PROD_REPO (ops review pass 5: the real-mode case below is one check away from docker and the lock)
        return subprocess.run(["bash", str(HARNESS / "prefix_grid.sh"), *args], capture_output=True, text=True,
                              env=_sandbox.env(**env))

    def test_syntax_and_dry_run(self):
        self.assertEqual(subprocess.run(["bash", "-n", str(HARNESS / "prefix_grid.sh")]).returncode, 0)
        r = self.sh("--dry-run", "WW_FOO=1", WW_IMAGE="white-whale:test", WW_BENCH_OUT="/tmp/pg-dry")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("L1: cold boot, fresh tier, WW_PREFIX_GRID=0", r.stdout)
        self.assertIn("I1: cold boot, fresh tier, WW_PREFIX_GRID=1 WW_IDLE_TOOL_PREFILL_MAX_TOKENS=131072", r.stdout)
        self.assertIn("K2 (legacy)", r.stdout)
        self.assertIn('BOOT_ENV="WW_PREFIX_GRID=1 WW_FOO=1" warm_bracket.sh C', r.stdout)
        self.assertIn("estimate: ~102 min", r.stdout)
        r = self.sh("--dry-run", IDLE="0", SHORT="1", COLD_MODES="both", GUARD="none")
        self.assertIn("--tool-results short --idle-cap 0", r.stdout)
        self.assertIn("K1L (legacy)", r.stdout)
        self.assertNotIn("guard-", r.stdout)
        self.assertNotEqual(self.sh("--dry-run", "nope").returncode, 0)
        self.assertNotEqual(self.sh("--dry-run", GUARD="maybe").returncode, 0)

    def test_real_run_requires_an_image(self):
        mark = _sandbox.log_size()
        r = self.sh(WW_IMAGE="")
        self.assertEqual(r.returncode, 2)
        self.assertIn("WW_IMAGE", r.stderr)
        self.assertEqual(_sandbox.blocked_since(mark), [], "refused before any docker, lock or production call")


if __name__ == "__main__":
    unittest.main()
