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


def misses(counts):
    """{(stage, expert): n} -> a draft_misses table (every other count 0)."""
    rows = [[0] * mp.DRAFT_EXPERTS for _ in range(mp.DRAFT_STAGES)]
    for (st, e), n in counts.items():
        rows[st][e] = n
    return rows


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

    def test_draft_budget_counts_whole_slots(self):
        self.assertEqual(mp.DRAFT_BUDGET_DEFAULT_MIB, 0)   # no draft list unless asked (review 2026-12-15, B1)
        self.assertEqual(mp.SLOT_BYTES, 13_315_584)
        self.assertEqual(mp.draft_experts_for_budget(mp.DRAFT_BUDGET_MIB), 128)   # the audit's 1.7 GB
        self.assertEqual(mp.draft_experts_for_budget(0), 0)
        self.assertEqual(mp.draft_experts_for_budget(12.6), 0)                  # one slot is 12.7 MiB
        for bad in (-1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                mp.draft_experts_for_budget(bad)

    def test_draft_list_takes_the_most_missed_with_stable_ties(self):
        s = stats()
        s["draft_misses"] = misses({(0, 5): 9, (2, 1): 9, (1, 7): 4, (0, 3): 1})
        self.assertEqual(mp.draft_list([(s, 1.0)], 2), {"0": [5], "2": [1]})       # tie 9/9: stage order
        self.assertEqual(mp.draft_list([(s, 1.0)], 3), {"0": [5], "1": [7], "2": [1]})
        # Only experts with a miss, however large the budget.
        self.assertEqual(mp.draft_list([(s, 1.0)], 100), {"0": [3, 5], "1": [7], "2": [1]})
        # No recorded misses or no budget: no list (the plan stays as before).
        self.assertIsNone(mp.draft_list([(stats(), 1.0)], 128))
        self.assertIsNone(mp.draft_list([(s, 1.0)], 0))
        # Several files: normalised, so a short run counts as much as a long one.
        long_run = stats()
        long_run["draft_misses"] = misses({(1, 0): 1000} | {(2, e): 10 for e in range(100)})
        short_run = stats()
        short_run["draft_misses"] = misses({(0, 9): 3})
        self.assertEqual(mp.draft_list([(long_run, 1.0), (short_run, 1.0)], 2), {"0": [9], "1": [0]})

    def test_draft_misses_shape_is_checked(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "s.json"
            bad = stats()
            bad["draft_misses"] = [[0] * mp.DRAFT_EXPERTS] * 2
            p.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                mp.load_stats(str(p))

    def test_cli_adds_the_draft_list_and_base_keeps_the_cold_lists(self):
        with tempfile.TemporaryDirectory() as d:
            st = stats(decode={(0, 1): 0})
            st["draft_misses"] = misses({(st_, e): 1 + e for st_ in range(3) for e in range(mp.DRAFT_EXPERTS)})
            path = Path(d) / "stats.json"
            path.write_text(json.dumps(st))
            out = Path(d) / "plan.json"
            # Default budget 0 (review 2026-12-15, B1): no draft list unless asked, the pre-existing shape.
            with contextlib.redirect_stdout(io.StringIO()) as text:
                self.assertEqual(mp.main([str(path), "100", "--out", str(out)]), 0)
            self.assertIn("draft list: none (budget 0)", text.getvalue())
            self.assertEqual(set(json.loads(out.read_text())), {"source", "cold"})
            with contextlib.redirect_stdout(io.StringIO()) as text:
                self.assertEqual(mp.main([str(path), "100", "--draft-budget-mib", str(mp.DRAFT_BUDGET_MIB),
                                          "--out", str(out)]), 0)
            self.assertIn("draft list: 128 drafter experts", text.getvalue())
            plan = json.loads(out.read_text())
            listed = [(int(k), e) for k, ids in plan["draft"].items() for e in ids]
            self.assertEqual(len(listed), 128)
            # The most-missed: ids 86-127 of every stage, then two of the three 85s (ties by stage); lists sorted.
            expected = {(s_, e) for s_ in range(3) for e in range(86, 128)} | {(0, 85), (1, 85)}   # 85: tie, stage order
            self.assertEqual(set(listed), expected)
            for ids in plan["draft"].values():
                self.assertEqual(ids, sorted(ids))
            self.assertEqual(plan["draft_summary"]["bytes"], 128 * mp.SLOT_BYTES)
            # --base: the base plan's fields and cold lists are kept byte for byte, only the draft list is added.
            base = Path(d) / "base.json"
            base_doc = {"source": "base", "cold": {"0": [1, 2], "7": [383]}, "summary": {"x": 1}}
            base.write_text(json.dumps(base_doc))
            out2 = Path(d) / "with-draft.json"
            with contextlib.redirect_stdout(io.StringIO()):
                mp.main(["--base", str(base), str(path), "--draft-budget-mib", "130", "--out", str(out2)])
            text2 = out2.read_text()
            self.assertTrue(text2.startswith(base.read_text()[:-1] + ", \"draft\": "))
            plan2 = json.loads(text2)
            self.assertEqual({k: plan2[k] for k in base_doc}, base_doc)
            self.assertEqual(sum(map(len, plan2["draft"].values())), 10)              # 130 MiB = 10 slots
            # --base without a budget refuses (default 0: it would only copy the base) ...
            with self.assertRaises(ValueError):
                mp.main(["--base", str(base), str(path), "--out", str(out2)])
            # ... and so does --base without draft_misses.
            old = Path(d) / "old.json"
            old.write_text(json.dumps(stats()))
            with self.assertRaises(ValueError):
                mp.main(["--base", str(base), str(old), "--draft-budget-mib", "130", "--out", str(out2)])
            # Budget 0: no draft key, the pre-existing shape.
            with contextlib.redirect_stdout(io.StringIO()):
                mp.main([str(path), "100", "--draft-budget-mib", "0", "--out", str(out)])
            self.assertEqual(set(json.loads(out.read_text())), {"source", "cold"})

    def test_cold_count_must_leave_both_sets_non_empty(self):
        with self.assertRaises(ValueError):
            mp.cold_set({(0, 0): 1.0}, 0)


if __name__ == "__main__":
    unittest.main()
