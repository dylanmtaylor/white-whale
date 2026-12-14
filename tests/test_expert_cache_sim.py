import _sandbox  # noqa: F401,I001  (first import: the test sandbox, tests/_sandbox.py)
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import expert_cache_sim as sim
import make_plan as mp

ALL = {(l, e) for l in range(mp.LAYERS) for e in range(mp.EXPERTS)}


def stats(weights):
    """{expert: decode count} for every layer -> a WW_EXPERT_STATS document."""
    row = [weights.get(e, 0) for e in range(mp.EXPERTS)]
    return {"layers": mp.LAYERS, "experts": mp.EXPERTS, "decode": [list(row) for _ in range(mp.LAYERS)],
            "prompt": [[0] * mp.EXPERTS for _ in range(mp.LAYERS)]}


def cache(slots):
    """Every expert cold (nothing pinned), `slots` LFU slots per device, no drafter slots."""
    return sim.Cache(ALL, slots, 0)


class Lfu(unittest.TestCase):
    def test_slots_for_gib_matches_the_engine_budget(self):
        self.assertEqual(sim.slots_for_gib(80), 6451)  # 12,902 over both GPUs (/metrics expert_cache.capacity)

    def test_evicts_the_lowest_count_then_the_oldest(self):
        c = cache(2)  # layer 0, even experts: device 0
        self.assertEqual(c.layer_pass(0, {0}), 1)
        self.assertEqual(c.layer_pass(0, {2}), 1)
        self.assertEqual(c.layer_pass(0, {0}), 0)  # hit: count 2
        self.assertEqual(c.layer_pass(0, {4}), 1)  # evicts 2 (count 1), keeps 0 (count 2)
        self.assertEqual(set(c.devices[0].resident), {(0, 0), (0, 4)})
        self.assertEqual(c.layer_pass(0, {2}), 1)  # 2's lifetime count is now 2; evicts 4 (count 1)
        self.assertEqual(set(c.devices[0].resident), {(0, 0), (0, 2)})
        # Equal counts (0 and 2 both 2): the older stamp goes.
        self.assertEqual(c.layer_pass(0, {6}), 1)
        self.assertEqual(set(c.devices[0].resident), {(0, 2), (0, 6)})

    def test_slots_touched_in_the_same_pass_are_not_evicted(self):
        c = cache(1)
        self.assertEqual(c.layer_pass(0, {0, 2}), 2)  # 2 cannot evict 0 (same pass): stays out
        self.assertEqual(set(c.devices[0].resident), {(0, 0)})
        self.assertEqual(c.layer_pass(0, {2}), 1)
        self.assertEqual(set(c.devices[0].resident), {(0, 2)})

    def test_hot_experts_never_miss_and_the_drafter_takes_device_one_slots(self):
        cold = {(0, 2)}
        c = sim.Cache(cold, mp.LAYERS * mp.EXPERTS, 10)
        hot = [mp.LAYERS * mp.EXPERTS // 2] * 2
        hot[mp.device(0, 2)] -= 1
        self.assertEqual(c.lfu_slots, [mp.LAYERS * mp.EXPERTS - hot[0], mp.LAYERS * mp.EXPERTS - hot[1] - 10])
        self.assertEqual(c.layer_pass(0, {0, 1, 2, 3}), 1)
        self.assertEqual(c.layer_pass(0, {0, 1, 2, 3}), 0)
        with self.assertRaises(ValueError):
            sim.Cache(set(), 100, 0)  # the hot set does not fit


class Routing(unittest.TestCase):
    def test_rows_pick_six_distinct_experts_with_mass(self):
        r = sim.Router(stats({e: 1 for e in range(10)}), random.Random(3))
        for _ in range(200):
            row = r.row(5)
            self.assertEqual(len(row), 6)
            self.assertTrue(row <= set(range(10)))

    def test_no_misses_when_nothing_is_cold_and_misses_fall_with_more_slots(self):
        s = stats({e: 1 + (e % 7) for e in range(64)})
        none = sim.run(set(), [(s, 50)], 3.0, mp.LAYERS * mp.EXPERTS // 2 + 1, 0, seed=1)
        self.assertEqual(none["misses_per_step"], 0.0)
        cold = {(l, e) for l in range(mp.LAYERS) for e in range(64)}
        small = sim.run(cold, [(s, 300)], 3.0, mp.LAYERS * mp.EXPERTS // 2 - 1280 + 16, 0, seed=1)
        large = sim.run(cold, [(s, 300)], 3.0, mp.LAYERS * mp.EXPERTS // 2 - 1280 + 600, 0, seed=1)
        self.assertGreater(small["misses_per_step_second_half"], large["misses_per_step_second_half"])
        self.assertEqual(large["lfu_slots"], [600, 600])
        # Deterministic for a seed.
        again = sim.run(cold, [(s, 300)], 3.0, mp.LAYERS * mp.EXPERTS // 2 - 1280 + 16, 0, seed=1)
        self.assertEqual(small, again)

    def test_a_plan_matching_the_workload_misses_less(self):
        # Workload uses experts 0-63 in every layer; plan A keeps them hot, plan B makes them cold.
        s = stats({e: 1 for e in range(64)})
        hot_ok = {(l, e) for l in range(mp.LAYERS) for e in range(64, 64 + 64)}
        hot_bad = {(l, e) for l in range(mp.LAYERS) for e in range(64)}
        slots = mp.LAYERS * mp.EXPERTS // 2 - 1280 + 100
        a = sim.run(hot_ok, [(s, 100)], 2.0, slots, 0, seed=2)
        b = sim.run(hot_bad, [(s, 100)], 2.0, slots, 0, seed=2)
        self.assertEqual(a["misses_per_step"], 0.0)
        self.assertGreater(b["misses_per_step"], 0.0)

    def test_phase_parse(self):
        self.assertEqual(sim.parse_phase("a/b.json:400"), ("a/b.json", 400))
        with self.assertRaises(ValueError):
            sim.parse_phase("a.json")


if __name__ == "__main__":
    unittest.main()
