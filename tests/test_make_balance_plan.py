import _sandbox  # noqa: F401,I001  (first import: the test sandbox, tests/_sandbox.py)
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import make_balance_plan as mbp


def stats(counts):
    """counts: {(layer, expert): n} -> a WW_EXPERT_STATS document."""
    decode = [[0] * mbp.EXPERTS for _ in range(mbp.LAYERS)]
    for (l, e), n in counts.items():
        decode[l][e] = n
    return {"layers": mbp.LAYERS, "experts": mbp.EXPERTS, "decode": decode,
            "prompt": [[0] * mbp.EXPERTS for _ in range(mbp.LAYERS)]}


class BalancePlan(unittest.TestCase):
    def test_replica_device_is_the_other_parity_device(self):
        # Layers 0-19: owner device 0 keeps even experts, so an even replica goes to device 1.
        self.assertEqual(mbp.replica_device(0, 4), 1)
        self.assertEqual(mbp.replica_device(0, 5), 0)
        self.assertEqual(mbp.replica_device(20, 4), 0)
        self.assertEqual(mbp.replica_device(39, 7), 1)

    def test_most_routed_hot_experts_within_budget_and_layer_cap(self):
        counts = {(0, e): 1000 - e for e in range(10)}
        counts[(1, 3)] = 5000
        counts[(1, 2)] = 4000  # cold below
        chosen, summary = mbp.from_stats(stats(counts), {(1, 2)}, gib_per_device=1.0, per_layer=4, slot_mib=12.68)
        self.assertEqual(chosen[1], [3])
        self.assertEqual(chosen[0], [0, 1, 2, 3])  # the layer cap keeps the top four
        self.assertNotIn(2, chosen.get(1, []))
        self.assertEqual(summary["replicas"], 5)
        total = sum(counts.values())
        self.assertAlmostEqual(summary["covered_share"], round((5000 + 1000 + 999 + 998 + 997) / total, 4))

    def test_budget_is_per_device(self):
        # 2 slots per device: layer 0's even experts all land on device 1.
        counts = {(0, e): 100 - e for e in range(0, 20, 2)}
        counts.update({(0, e): 50 - e for e in range(1, 20, 2)})
        chosen, summary = mbp.from_stats(stats(counts), set(), gib_per_device=2 * 12.68 / 1024, per_layer=99,
                                         slot_mib=12.68)
        self.assertEqual(chosen[0], [0, 2, 1, 3])
        self.assertEqual((summary["replicas_dev0"], summary["replicas_dev1"]), (2, 2))

    def test_wrong_shape_is_refused(self):
        with self.assertRaises(ValueError):
            mbp.from_stats({"layers": 43, "experts": 384, "decode": []}, set(), 1.0, 4, 12.68)

    def test_synthetic_plan_skips_cold_experts_and_parses_in_the_engine_format(self):
        chosen, summary = mbp.synthetic({(0, 0), (0, 2)}, 3)
        self.assertEqual(chosen[0], [1, 3, 4])
        self.assertEqual(summary["replicas"], 3 * mbp.LAYERS)
        with tempfile.TemporaryDirectory() as d:
            cold = Path(d) / "cold.json"
            cold.write_text(json.dumps({"cold": {"0": [0, 2]}}))
            out = Path(d) / "plan.json"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(mbp.main(["--synthetic", "2", "--cold", str(cold), "--out", str(out)]), 0)
            plan = json.loads(out.read_text())
            self.assertEqual(plan["replicate"]["0"], [1, 3])
            self.assertEqual(plan["replicate"]["39"], [0, 1])
            self.assertTrue(all(isinstance(k, str) and 0 <= int(k) < 40 for k in plan["replicate"]))


if __name__ == "__main__":
    unittest.main()
