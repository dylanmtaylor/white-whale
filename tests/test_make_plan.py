import _sandbox  # noqa: F401,I001  (first import: the test sandbox, tests/_sandbox.py)
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import make_plan as mp


def stats(decode=None, prompt=None):
    """{(layer, expert): n} maps -> a WW_EXPERT_STATS document (every other count 1)."""
    out = {"layers": mp.LAYERS, "experts": mp.EXPERTS}
    for kind, counts in (("decode", decode or {}), ("prompt", prompt or {})):
        rows = [[1] * mp.EXPERTS for _ in range(mp.LAYERS)]
        for (l, e), n in counts.items():
            rows[l][e] = n
        out[kind] = rows
    return out


class MakePlan(unittest.TestCase):
    def test_device_follows_the_parity_split(self):
        self.assertEqual((mp.device(0, 0), mp.device(0, 1)), (0, 1))
        self.assertEqual((mp.device(20, 0), mp.device(39, 7)), (1, 0))

    def test_single_file_ranks_by_weighted_decode_plus_prompt_with_stable_ties(self):
        # Everything scores 50 * 1 + 1 = 51, except three cheaper experts.
        s = stats(decode={(3, 7): 0, (5, 1): 0}, prompt={(3, 7): 0, (9, 9): 0})
        score = mp.scores([(s, 1.0)], 50.0)
        self.assertEqual(mp.cold_set(score, 1), {(3, 7)})            # 0
        self.assertEqual(mp.cold_set(score, 3), {(3, 7), (5, 1), (9, 9)})  # 1, 50 (layer 5 before 9)
        # Ties break by (layer, expert): the fourth coldest is the first 51 in layer order.
        self.assertEqual(mp.cold_set(score, 4) - mp.cold_set(score, 3), {(0, 0)})

    def test_several_files_count_equally_whatever_their_totals(self):
        # File A (small run) says expert (0, 2) is hot; file B (1000x longer run) says (0, 4) is hot.
        a = stats(decode={(0, 2): 500})
        b = stats(decode={(l, e): 1000 for l in range(mp.LAYERS) for e in range(mp.EXPERTS)} | {(0, 4): 500_000})
        score = mp.scores([(a, 1.0), (b, 1.0)], 50.0)
        # Both stand out of the uniform rest by the same normalised margin order: both stay hot.
        ranked = sorted(score, key=lambda k: (score[k], k))
        self.assertIn((0, 2), ranked[-2:])
        self.assertIn((0, 4), ranked[-2:])
        # Weight 0 for B: only A counts.
        score_a = mp.scores([(a, 1.0), (b, 0.0)], 50.0)
        self.assertEqual(max(score_a, key=score_a.get), (0, 2))

    def test_parse_input_weights(self):
        self.assertEqual(mp.parse_input("x.json"), ("x.json", 1.0))
        self.assertEqual(mp.parse_input("x.json:2.5"), ("x.json", 2.5))
        self.assertEqual(mp.parse_input("dir:x.json"), ("dir:x.json", 1.0))
        with self.assertRaises(ValueError):
            mp.parse_input("x.json:-1")
        # inf * 0 would make NaN scores, and NaN breaks the sort (review 2026-12-13).
        for bad in ("x.json:inf", "x.json:nan"):
            with self.assertRaises(ValueError):
                mp.parse_input(bad)

    def test_all_zero_weights_are_refused(self):
        stats = {"decode": [[1] * mp.EXPERTS] * mp.LAYERS, "prompt": [[1] * mp.EXPERTS] * mp.LAYERS}
        with self.assertRaises(ValueError):
            mp.scores([(stats, 0.0), (stats, 0.0)], 50.0)

    def test_wrong_shape_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "s.json"
            p.write_text(json.dumps({"layers": 43, "experts": 384}))
            with self.assertRaises(ValueError):
                mp.load_stats(str(p))

    def test_cli_writes_the_engine_format_and_a_summary(self):
        with tempfile.TemporaryDirectory() as d:
            coding = Path(d) / "coding.json"
            planning = Path(d) / "planning.json"
            coding.write_text(json.dumps(stats(decode={(0, 1): 0})))
            planning.write_text(json.dumps(stats(decode={(1, 2): 0})))
            out = Path(d) / "plan.json"
            with contextlib.redirect_stdout(io.StringIO()) as text:
                self.assertEqual(mp.main([f"{coding}:1", f"{planning}:1", "100", "--out", str(out)]), 0)
            self.assertIn("hot set per device", text.getvalue())
            plan = json.loads(out.read_text())
            cold = {(int(l), e) for l, ids in plan["cold"].items() for e in ids}
            self.assertEqual(len(cold), 100)
            self.assertTrue({(0, 1), (1, 2)} <= cold)
            for ids in plan["cold"].values():
                self.assertEqual(ids, sorted(ids))
            self.assertEqual([i["weight"] for i in plan["inputs"]], [1.0, 1.0])
            s = plan["summary"]
            self.assertEqual(s["hot_dev0"] + s["hot_dev1"], mp.LAYERS * mp.EXPERTS - 100)
            # One file: no inputs / summary fields, the pre-existing shape.
            with contextlib.redirect_stdout(io.StringIO()):
                mp.main([str(coding), "100", "--out", str(out)])
            self.assertEqual(set(json.loads(out.read_text())), {"source", "cold"})

    def test_cold_count_must_leave_both_sets_non_empty(self):
        with self.assertRaises(ValueError):
            mp.cold_set({(0, 0): 1.0}, 0)


if __name__ == "__main__":
    unittest.main()
