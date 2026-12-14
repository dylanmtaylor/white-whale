"""confidence_replay.py: synthetic traces with hand-computed answers, plus a golden sample in the server log formats
(the legacy `draft-confidence kept accepted scores` line and the 2026-12-07 attributed line, docker -t timestamps)."""
import _sandbox  # noqa: F401,I001  (first import: the test sandbox, tests/_sandbox.py)
import gzip
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks" / "harness" / "analysis"))
import confidence_replay as cr  # noqa: E402


def line(kept, acc, scores, session, step, rnd, source="learned", width=4, sessions=1, pos=100, prompt=90,
         committed=None):
    committed = committed if committed is not None else list(range(acc + 1))
    s = "[" + ", ".join(repr(float(x)) for x in scores) + "]"
    c = "[" + ", ".join(str(x) for x in committed) + "]"
    return (f"draft-confidence kept={kept} accepted={acc} scores={s} session={session} step={step} round={rnd} "
            f"source={source} width={width} sessions={sessions} solo={int(sessions == 1)} pos={pos} prompt={prompt} "
            f"committed={c}")


# Session 1 alone (one round per step), then sessions 2 and 3 together in step 10.
SOLO = [
    line(4, 3, [0.9, 0.8, 0.3, 0.2], 1, 0, 0),
    line(4, 0, [0.35, 0.9, 0.9, 0.9], 1, 1, 1),
    line(4, 4, [0.95, 0.95, 0.95, 0.95], 1, 2, 2),
    line(10, 6, [], 1, 3, 3, source="lookup"),
]
MULTI = [
    line(2, 2, [0.6, 0.45], 2, 10, 0, width=2, sessions=2),
    line(2, 1, [0.55, 0.52], 3, 10, 0, width=2, sessions=2),
]


def rounds(lines, phase="all"):
    rs, _ = cr.read_log(lines)
    for r in rs:
        r.phase = phase
    return rs


class PolicyTests(unittest.TestCase):
    def keeps(self, spec, solo=True):
        p = cr.Policy.parse(spec)
        return [p.keep(r.scores, solo) for r in rounds(SOLO[:3])]

    def test_rules(self):
        self.assertEqual(self.keeps("fixed:0.4"), [2, 0, 4])
        self.assertEqual(self.keeps("none"), [4, 4, 4])
        self.assertEqual(self.keeps("survival:0.5"), [2, 0, 4])
        self.assertEqual(self.keeps("cap:2"), [2, 2, 2])
        self.assertEqual(self.keeps("depth:0.3,0.85"), [1, 4, 4])
        self.assertEqual(self.keeps("ramp:0.3,0.3"), [2, 3, 3])  # thresholds 0.3, 0.6, 0.9, 1.2
        self.assertEqual(self.keeps("fixed:0.2+cap:3"), [3, 3, 3])
        # Solo/multi sides.
        self.assertEqual(self.keeps("fixed:0.4/cap:1", solo=False), [1, 1, 1])

    def test_survival_is_cumulative(self):
        p = cr.Policy.parse("survival:0.6")
        self.assertEqual(p.keep([0.9, 0.8, 0.8], True), 2)  # 0.9, 0.72, 0.576 < 0.6


class ReplayTests(unittest.TestCase):
    def test_round_exactness(self):
        r = rounds(SOLO[:1])[0]
        # keep 2 of a 4-wide proposal whose first 3 tokens land: accepts 2, commits 3, 3 rows, cut below accepted.
        self.assertEqual(cr.replay_round(r, cr.Policy.parse("fixed:0.4")), (2, 2, 3, False, True))
        self.assertEqual(cr.replay_round(r, None), (4, 3, 5, False, False))
        look = rounds(SOLO[3:])[0]
        self.assertEqual(cr.replay_round(look, cr.Policy.parse("cap:1")), (10, 6, 11, False, False))

    def test_solo_fixture_totals_and_prediction(self):
        rs = rounds(SOLO, "c1")
        prod = cr.replay(rs, cr.Policy.parse(cr.PRODUCTION), "c1")
        self.assertEqual((prod.steps, prod.tokens, prod.rows), (4, 16, 20))
        self.assertEqual(prod.rounds, {"learned": 3, "lookup": 1, "target": 0})
        self.assertEqual((prod.learned_proposed, prod.learned_accepted), (6, 6))
        self.assertEqual(prod.cut_below_accepted, 1)
        trace = cr.replay(rs, None, "c1")
        self.assertEqual((trace.tokens, trace.rows), (17, 26))
        res = cr.evaluate({"c1": rs}, cr.Policy.parse("none"), cr.Policy.parse(cr.PRODUCTION),
                          {"c1": cr.Cost(20.0, 1.0)})["c1"]["prediction"]
        self.assertAlmostEqual(res["step_ms"], 21.5)
        self.assertAlmostEqual(res["tok_s"], 1000 * 17 / 4 / 21.5)
        self.assertAlmostEqual(res["ref_tok_s"], 200.0)
        self.assertAlmostEqual(res["delta_pct"], 100 * ((1000 * 17 / 4 / 21.5) / 200 - 1))

    def test_multi_session_step_uses_multi_side(self):
        rs = rounds(MULTI, "c6")
        prod = cr.replay(rs, cr.Policy.parse(cr.PRODUCTION), "c6")
        # 0.5 gate: session 2 keeps 1 (0.45 < 0.5), lands 1; session 3 keeps 2, lands 1. One step.
        self.assertEqual((prod.steps, prod.rows, prod.tokens, prod.sessions_sum), (1, 5, 4, 2))
        solo_only = cr.replay(rs, cr.Policy.parse("fixed:0.9/none"), "c6")
        self.assertEqual((solo_only.rows, solo_only.tokens), (6, 5))

    def test_inexact_when_policy_keeps_more_than_traced_and_all_landed(self):
        rs = rounds(["draft-confidence kept=2 accepted=2 scores=[0.9, 0.8, 0.3]",
                     "draft-confidence kept=2 accepted=1 scores=[0.9, 0.8, 0.3]"])
        rep = cr.replay(rs, cr.Policy.parse("fixed:0.2"), "x")
        self.assertEqual(rep.inexact, 1)
        self.assertEqual(rep.gated, 2)
        self.assertEqual((rep.steps, rep.tokens, rep.rows), (2, 3 + 2, 4 + 4))

    def test_default_costs(self):
        self.assertEqual(cr.cost_for("c1", {}, 1.0, None, None), cr.Cost(23.03, 1.0))
        self.assertEqual(cr.cost_for("c6", {}, 5.4, None, 0.8), cr.Cost(62.7, 0.8))
        self.assertEqual(cr.cost_for("prime", {}, 5.0, None, None), cr.Cost(62.7, 0.9))
        self.assertEqual(cr.cost_for("custom", {"custom": cr.Cost(10, 2)}, 1, None, None), cr.Cost(10, 2))


class HistogramTests(unittest.TestCase):
    def test_histogram(self):
        h = cr.histogram(rounds(SOLO))
        self.assertEqual(h["learned_rounds"], 3)
        self.assertEqual(h["accepted_histogram"], [1, 0, 0, 1, 1])
        self.assertAlmostEqual(h["first_miss_rate"], 1 / 3)
        self.assertEqual((h["miss_after_miss"], h["miss_after_miss_pairs"]), (0.0, 1))
        self.assertAlmostEqual(h["mean_accepted_given_hit"], 3.5)
        self.assertAlmostEqual(h["full_accept_rate"], 1 / 3)
        d = h["depth"]
        self.assertEqual([x["reached"] for x in d], [3, 2, 2, 2])
        self.assertEqual([round(x["accept_rate"], 4) for x in d], [round(2 / 3, 4), 1.0, 1.0, 0.5])
        self.assertAlmostEqual(d[0]["mean_score"], (0.9 + 0.35 + 0.95) / 3)


class SweepTests(unittest.TestCase):
    def test_guard_and_ranking(self):
        fixtures = {"c1": rounds(SOLO, "c1"), "c6": rounds(MULTI, "c6")}
        costs = {"c1": cr.Cost(20.0, 1.0), "c6": cr.Cost(40.0, 1.0)}
        rows = cr.sweep(fixtures, ["fixed:0.4/fixed:0.5", "none/fixed:0.5", "fixed:0.4/none", "cap:1"],
                        cr.Policy.parse(cr.PRODUCTION), costs, guard=("c6",))
        by = {r["policy"]: r for r in rows}
        self.assertAlmostEqual(by["fixed:0.4/fixed:0.5"]["c1_delta_pct"], 0.0)
        # The ungated multi side adds one row (41 ms) and one token: 5/41 > 4/40, guard passes.
        self.assertTrue(by["fixed:0.4/none"]["ok"])
        # cap:1 everywhere: c6 rows 4, tokens 4 -> 4/39 > 4/40: ok; c1 tokens 2+1+2+7=12 over rows 2+2+2+11=17.
        self.assertTrue(by["cap:1"]["ok"])
        oks = [r for r in rows if r["ok"]]
        self.assertEqual(rows[:len(oks)], oks)
        self.assertEqual([r["c1_tok_s"] for r in oks], sorted((r["c1_tok_s"] for r in oks), reverse=True))

    def test_candidates_parse(self):
        for spec in cr.sweep_candidates():
            cr.Policy.parse(spec)


# The format the engine prints (src/round_trace.rs test literal) and the legacy line, with `docker logs -t` stamps.
GOLDEN_LOG = """\
2026-12-07T10:00:00.000000000Z serving on 0.0.0.0:8001
2026-12-07T10:00:01.100000000Z draft-confidence kept=7 accepted=2 scores=[0.9, 0.75, 0.125, 0.5, 0.3, 0.2, 0.1] session=3 step=41 round=17 source=learned width=7 sessions=6 solo=0 pos=404200 prompt=404151 committed=[11, 12, 13]
2026-12-07T10:00:01.100000500Z draft-confidence kept=48 accepted=39 scores=[] session=4 step=41 round=5 source=lookup width=7 sessions=6 solo=0 pos=404300 prompt=404151 committed=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40]
2026-12-07T10:00:01.200000000Z step-timing steps=256 sessions=5.45 base_rows=37.3 draft_width=37.3 draft_ms=7.20 forward_ms=53.60 finish_ms=1.90
2026-12-07T10:00:05.000000000Z draft-confidence kept=9 accepted=7 scores=[0.99, 0.98, 0.97, 0.9, 0.8, 0.7, 0.6, 0.45, 0.35] session=7 step=99 round=0 source=learned width=9 sessions=1 solo=1 pos=404160 prompt=404151 committed=[1, 2, 3, 4, 5, 6, 7, 8]
2026-12-07T10:00:05.100000000Z draft-confidence kept=0 accepted=0 scores=[] session=7 step=100 round=1 source=target width=0 sessions=1 solo=1 pos=404168 prompt=404151 committed=[9]
2026-12-07T10:00:09.000000000Z draft-confidence kept=5 accepted=5 scores=[0.9, 0.88, 0.7, 0.6, 0.45]
2026-12-07T10:00:09.100000000Z draft-confidence kept=3 accepted=0 scores=[0.3, 0.9, 0.9, 0.9]
"""
GOLDEN_META = """\
start 2026-12-07T09:58:00+00:00 label=T kind=trace
serving 2026-12-07T10:00:00+00:00
phase_start_c6 2026-12-07T10:00:01+00:00
phase_c6 2026-12-07T10:00:02+00:00
phase_start_c1 2026-12-07T05:00:04-05:00
phase_c1 2026-12-07T10:00:06+00:00
phase_start_legacy 2026-12-07T10:00:08+00:00
phase_legacy 2026-12-07T10:00:10+00:00
"""


class GoldenTests(unittest.TestCase):
    def test_parse_engine_line(self):
        rs, ts = cr.read_log(GOLDEN_LOG.splitlines())
        self.assertEqual(len(rs), 6)
        self.assertEqual(len(ts), 1)
        r = rs[0]
        self.assertEqual((r.kept, r.accepted, r.session, r.step, r.round, r.source, r.width, r.sessions, r.solo,
                          r.pos, r.prompt, r.committed),
                         (7, 2, 3, 41, 17, "learned", 7, 6, False, 404200, 404151, [11, 12, 13]))
        self.assertEqual(r.scores, [0.9, 0.75, 0.125, 0.5, 0.3, 0.2, 0.1])
        self.assertEqual(len(rs[1].committed), 40)
        self.assertTrue(rs[4].legacy and rs[5].legacy)
        self.assertAlmostEqual(ts[0].step_ms, 62.7)

    def test_golden_report(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "T.server.log.gz"
            with gzip.open(log, "wt") as f:
                f.write(GOLDEN_LOG)
            meta = Path(d) / "T.meta"
            meta.write_text(GOLDEN_META)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cr.main([str(log), "--phases", str(meta), "--json", "--histogram",
                              "--policy", cr.PRODUCTION, "--policy", "none"])
            self.assertEqual(rc, 0)
            rep = json.loads(buf.getvalue())
        self.assertEqual(rep["fixtures"], ["c1", "c6", "legacy"])
        self.assertEqual(rep["legacy_lines"], 2)
        self.assertEqual(rep["step_timing"]["c6"]["windows"], 1)
        t = rep["trace"]
        # c6: one step (41), learned 2 + 1 committed, lookup 39 + 1; rows 8 + 49.
        self.assertEqual((t["c6"]["steps"], t["c6"]["tokens_per_step"], t["c6"]["rows_per_step"]), (1, 43.0, 57.0))
        # c1: learned 7 + 1 then target-only 1 token; rows 10 + 1.
        self.assertEqual((t["c1"]["steps"], t["c1"]["tokens_per_step"], t["c1"]["rows_per_step"]), (2, 4.5, 5.5))
        self.assertEqual(t["legacy"]["steps"], 2)
        self.assertEqual(t["legacy"]["gated_learned_rounds"], 1)
        self.assertEqual(t["c1"]["gated_learned_rounds"], 0)
        prod = rep["policies"][cr.PRODUCTION]
        # c6 multi gate 0.5: keep 2 (0.125 < 0.5 at position 3), accepted 2 -> unchanged tokens, rows 3 + 49.
        self.assertEqual((prod["c6"]["tokens_per_step"], prod["c6"]["rows_per_step"]), (43.0, 52.0))
        # c1 solo gate 0.4: keep 8 (0.35 < 0.4 at 9), accepted 7: rows 9 + 1.
        self.assertEqual((prod["c1"]["tokens_per_step"], prod["c1"]["rows_per_step"]), (4.5, 5.0))
        self.assertAlmostEqual(prod["c1"]["prediction"]["delta_pct"], 0.0)
        self.assertAlmostEqual(prod["c1"]["prediction"]["tok_s"], 1000 * 4.5 / 23.03)
        # legacy fixture (solo assumed): gate 0.4 keeps all 5 of [0.9 .. 0.45] (5 landed: 6 tokens, 6 rows);
        # [0.3 ..] keeps 0 (1 token, 1 row).
        self.assertEqual((prod["legacy"]["tokens_per_step"], prod["legacy"]["rows_per_step"]), (3.5, 3.5))
        none = rep["policies"]["none"]
        # Ungated c1 adds one row per learned step: 23.03 + 1.0 * 0.5 ms.
        self.assertAlmostEqual(none["c1"]["prediction"]["step_ms"], 23.53)
        self.assertAlmostEqual(none["c6"]["prediction"]["step_ms"], 62.7 + 0.9 * 5)
        h = rep["histogram"]["c1"]
        self.assertEqual(h["accepted_histogram"], [0, 0, 0, 0, 0, 0, 0, 1, 0, 0])


class CliTests(unittest.TestCase):
    def test_sweep_and_text_output_run(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "x.log"
            log.write_text("\n".join(SOLO + MULTI) + "\n")
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(cr.main([str(log), "--group", "none", "--sweep", "--c1", "all", "--guard", "",
                                          "--histogram", "--per-session"]), 0)
            out = buf.getvalue()
        self.assertIn("sweep (top", out)
        self.assertIn("histogram all", out)
        self.assertIn("per session", out)


if __name__ == "__main__":
    unittest.main()
