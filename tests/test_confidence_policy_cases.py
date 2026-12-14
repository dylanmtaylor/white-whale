"""tests/confidence_policy_cases.json against confidence_replay.Policy: the fixture the engine's gate-policy evaluator
(`src/confidence_policy.rs`) is tested on must still be what the replay tool computes."""
import _sandbox  # noqa: F401,I001  (first import: the test sandbox, tests/_sandbox.py)
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks" / "harness" / "analysis"))
sys.path.insert(0, str(ROOT / "tests"))
import confidence_replay as cr  # noqa: E402
import gen_confidence_policy_cases as gen  # noqa: E402


class FixtureTests(unittest.TestCase):
    def setUp(self):
        self.doc = json.loads((ROOT / "tests" / "confidence_policy_cases.json").read_text())

    def test_fixture_matches_replay_tool(self):
        cases = self.doc["cases"]
        self.assertGreaterEqual(len(cases), 300)
        for i, c in enumerate(cases):
            keep = cr.Policy.parse(c["policy"]).keep([float(s) for s in c["scores"]], c["solo"])
            self.assertEqual(keep, c["keep"], f"case {i}: {c}")

    def test_f32_scores_are_shortest_f32_text(self):
        for c in self.doc["cases"]:
            if c["f32"]:
                for s in c["scores"]:
                    self.assertEqual(gen.f32_text(float(s)), s)

    def test_fixture_covers_edges(self):
        cases = self.doc["cases"]
        self.assertTrue(any(not c["scores"] for c in cases), "empty scores")
        self.assertTrue(any(len(c["scores"]) == 1 for c in cases), "K = 1")
        self.assertTrue(any(c["keep"] == len(c["scores"]) > 0 for c in cases), "all kept")
        self.assertTrue(any(c["keep"] == 0 and c["scores"] for c in cases), "none kept")
        self.assertTrue(any("survival" in c["policy"] and {"0.0", "1.0"} & set(c["scores"]) for c in cases))


class TraceNameTests(unittest.TestCase):
    def test_policy_field_is_read_and_ignored_by_replay(self):
        line = ("draft-confidence kept=1 accepted=0 scores=[0.6, 0.3] session=1 step=2 round=0 source=learned "
                "width=2 sessions=1 solo=1 pos=10 prompt=8 committed=[5] policy=survival:0.25/fixed:0.5")
        r = cr.parse_line(line)
        self.assertEqual((r.kept, r.accepted, r.scores, r.sessions), (1, 0, [0.6, 0.3], 1))
        self.assertEqual(r.policy, "survival:0.25/fixed:0.5")
        # survival:0.25 on [0.6, 0.3]: products 0.6, 0.18 -> keeps 1, as traced.
        self.assertEqual(cr.policy_mismatches([r]), (1, 0))
        bad = cr.parse_line(line.replace("kept=1", "kept=2"))
        self.assertEqual(cr.policy_mismatches([r, bad]), (2, 1))
        # Lines without the field (default engine) are not checked.
        plain = cr.parse_line(line.replace(" policy=survival:0.25/fixed:0.5", ""))
        self.assertIsNone(plain.policy)
        self.assertEqual(cr.policy_mismatches([plain]), (0, 0))


if __name__ == "__main__":
    unittest.main()
