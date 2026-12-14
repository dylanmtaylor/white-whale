"""CPU checks for the WW_PROMPT_ORDER policy model in prefill_pipeline_sim.py (`policies`, `fixture`)."""
import _sandbox  # noqa: F401,I001  (first import: the test sandbox, tests/_sandbox.py)
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks" / "harness" / "analysis"))
import prefill_pipeline_sim as sim  # noqa: E402


class ParseTests(unittest.TestCase):
    def test_orders_parse_like_the_engine(self):
        self.assertEqual(sim.parse_order(None), ("rr",))
        self.assertEqual(sim.parse_order("arrival"), ("arrival", None, None, None))
        self.assertEqual(sim.parse_order("arrival:3"), ("arrival", 3, None, None))
        self.assertEqual(sim.parse_order("arrival:short=16384"), ("arrival", None, 16384, 2))
        self.assertEqual(sim.parse_order("arrival:short"), ("arrival", None, 16384, 2))
        self.assertEqual(sim.parse_order("arrival:burst=1:4:short=9"), ("arrival", 4, 9, 1))
        for bad in ("fifo", "arrival:", "arrival:0", "arrival:burst=2", "arrival:short=0", "arrival:2:3",
                    "arrival:short=1:short=2"):
            with self.assertRaises(ValueError, msg=bad):
                sim.parse_order(bad)

    def test_checkpoints_match_the_engine(self):
        # src/model.rs prefix_boundaries_and_draft_observations_cover_each_live_window
        self.assertEqual(sim.checkpoints(1025, 64), [256, 512, 1024])
        self.assertEqual(sim.checkpoints(1050, 48), [384, 768, 1024])
        self.assertEqual(sim.checkpoints(33, 32), [])
        self.assertEqual(sim.checkpoints(25_625, 8192), [8192, 16384, 24576, 25600])
        self.assertEqual(sim.checkpoints(505_082, 8192)[-1], 505_024)
        # the r80 probe: 195743 tokens -> the chunk ending at 195712 and a 31-row tail
        self.assertEqual(sim.checkpoints(195_743)[-2:], [184_320, 195_712])


class PolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = sim.policies(quiet=True)

    def test_calibration_against_r80(self):
        prime, probe = self.r["prime6"], self.r["probe"]
        # rr prime 204.6 s measured (controls 204.2-204.8), arrival mean first token 121.5 s, first 34.7 s
        self.assertAlmostEqual(prime["rr"]["wall_s"], 203.1, delta=0.05)
        self.assertAlmostEqual(prime["arrival"]["long_ttft_mean_s"], 121.9, delta=0.05)
        self.assertAlmostEqual(prime["arrival"]["long_ttft_s"][0], 33.9, delta=0.05)
        # probe: rr 2.37 s server-side (2.51 client), arrival 12.37 / 12.63 server-side
        self.assertAlmostEqual(probe["rr"]["short_ttft_mean_s"], 2.9, delta=0.05)
        self.assertAlmostEqual(probe["arrival"]["short_ttft_mean_s"], 11.87, delta=0.05)

    def test_short_bypass(self):
        prime, probe, agents, stream = (self.r[k] for k in ("prime6", "probe", "agents", "stream"))
        x = "arrival:short=16384"
        # the prime has no short prompt: identical to arrival
        self.assertEqual(prime[x], prime["arrival"])
        # starvation probe: the short prompt no longer waits for the long one (gate: <= 1.3 x rr's 2.5 s)
        self.assertAlmostEqual(probe[x]["short_ttft_mean_s"], 1.1, delta=0.05)
        self.assertLess(probe[x]["short_ttft_mean_s"], probe["rr"]["short_ttft_mean_s"])
        self.assertLess(probe[x]["long_ttft_mean_s"], probe["rr"]["long_ttft_mean_s"])
        # agents: short turns faster than rr and arrival, the cold prompt faster than rr
        self.assertAlmostEqual(agents[x]["short_ttft_mean_s"], 1.16, delta=0.05)
        self.assertLess(agents[x]["short_ttft_mean_s"], agents["rr"]["short_ttft_mean_s"])
        self.assertLess(agents[x]["short_ttft_max_s"], agents["arrival"]["short_ttft_max_s"])
        self.assertLess(agents[x]["long_ttft_mean_s"], agents["rr"]["long_ttft_mean_s"])
        # the burst bound: without it a stream of short prompts holds the long one until the stream ends
        unbounded = stream["arrival:short=16384:burst=1000000"]["long_ttft_mean_s"]
        self.assertAlmostEqual(stream[x]["long_ttft_mean_s"], 23.84, delta=0.05)
        self.assertLess(stream["arrival:short=16384:burst=1"]["long_ttft_mean_s"], stream[x]["long_ttft_mean_s"])
        self.assertLess(stream[x]["long_ttft_mean_s"], unbounded - 20)

    def test_pins_keep_early_finishers_in_ram(self):
        tier = self.r["ram_tier_prime6"]
        self.assertEqual(tier["rr"], list(range(6)))
        self.assertEqual(tier["arrival"], [3, 4, 5])
        self.assertEqual(tier["arrival:short=16384"], [3, 4, 5])
        self.assertEqual(tier["arrival:short=16384 +pin"], list(range(6)))

    def test_deterministic(self):
        self.assertEqual(sim.policies(quiet=True), self.r)


class FixtureTests(unittest.TestCase):
    def test_fixture_is_current(self):
        """The Rust test `scheduler_matches_the_simulator_fixture` replays this file through `Scheduler`."""
        stored = json.loads((ROOT / "tests" / "prompt_order_fixture.json").read_text())
        self.assertEqual(json.loads(json.dumps(sim.fixture())), stored)
        orders = {c["order"] for c in stored["cases"]}
        self.assertTrue({"rr", "arrival", "arrival:short=16384", "arrival:3:short=8192:burst=3"} <= orders)


if __name__ == "__main__":
    unittest.main()
