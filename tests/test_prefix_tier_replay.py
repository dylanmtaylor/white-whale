"""benchmarks/harness/analysis/prefix_tier_replay.py against session W's raw data (docs/notes/
burst-ttft-and-share-extents-2026-12-13.md section 9): the replay of the measured rules reproduces every arm's RAM
bytes, burst counters and wave-1 restore sources, and `WW_PREFIX_EVICT=chain` keeps every last_prefix. CPU only."""
import _sandbox  # noqa: F401,I001  (first import: the test sandbox, tests/_sandbox.py)
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks" / "harness" / "analysis"))
import prefix_tier_replay as ptr  # noqa: E402  # type: ignore[import-not-found]

W = ROOT / "benchmarks" / "results" / "agents" / "session-w-20261213"


class CheckpointTests(unittest.TestCase):
    def test_store_points_match_src_model_checkpoints(self):
        self.assertEqual(ptr.checkpoints(404_000), [12_288, 24_576, 49_152, 98_304, 196_608, 393_216, 403_968])
        self.assertEqual(ptr.checkpoints(404_170)[-2:], [393_216, 404_160])


@unittest.skipUnless((W / "X2a" / "runs" / "server.log.gz").exists(), "session W raw data not present")
class SessionWReplayTests(unittest.TestCase):
    def arm(self, name):
        return ptr.read_arm(str(W / name))

    def test_measured_rules_reproduce_every_arm(self):
        lost = {}
        for name in ptr.ARMS:
            arm = self.arm(name)
            r = ptr.replay(arm)
            self.assertEqual(r["prime_bytes"], arm["metrics"]["prime"]["prefix_tier"]["ram_bytes"], name)
            self.assertEqual(r["c6_bytes"], arm["metrics"]["c6"]["prefix_tier"]["ram_bytes"], name)
            self.assertEqual(r["warm"], arm["warm"], name)
            measured = {k: v for k, v in ptr.measured_bursts(arm["metrics"]["c6"]).items() if k[0] <= 5}
            self.assertEqual(ptr.replayed_bursts(r["counts"]), measured, name)
            lost[name] = r["lost"]
        # rr: the prompts that finished a step early; oldest + arrival: the first three; burst + arrival: the
        # first two, pushed out by the last prompt's stores that landed after the burst closed.
        self.assertEqual(lost, {"C1": [404155], "C2": [404155, 404160], "X1a": [404170, 404156, 404155],
                                "X1b": [404151, 404155, 404165], "X2a": [404155, 404160],
                                "X2b": [404165, 404160]})

    def test_chain_keeps_every_last_prefix_under_both_orders(self):
        for name in ptr.ARMS:
            for protect in (False, True):
                r = ptr.replay(self.arm(name), "chain", protect)
                self.assertEqual(r["lost"], [], (name, protect))
                self.assertTrue(all(src == "ram" for _, src in r["warm"]), (name, protect))


X = ROOT / "benchmarks" / "results" / "agents" / "session-x-20261213"


@unittest.skipUnless((X / "P1" / "runs" / "server.log.gz").exists(), "session X raw data not present")
class SessionXEssayReplayTests(unittest.TestCase):
    """The 400k essays of session X (report section 4): the replay with 64-token supersession and the engine's
    release-on-restore reproduces the tier of every essay restore on all nine boots; the fix (a restore keeps the
    protection) predicts protect's pass 2 back at chain's 3 of 6 from RAM."""

    def test_engine_semantics_reproduce_every_essay_restore(self):
        for row in ptr.essays_table(str(X), ptr.ESSAY_ARMS):
            self.assertEqual(row["match"], row["n"], row)
        p2 = {r["arm"]: r["ram_measured"] for r in ptr.essays_table(str(X), ptr.ESSAY_ARMS) if r["phase"] == "pass 2 prime"}
        self.assertEqual(p2, {"C1": 1, "C2": 3, "R1": 3, "R2": 3, "R3": 3, "Y1": 3, "Y2": 3, "P1": 0, "P2": 0})

    def test_chunk_multiple_hypothesis_misses_the_protect_arms(self):
        rows = ptr.essays_table(str(X), ["P1", "P2"], chunk_only=True)
        self.assertLess(sum(r["match"] for r in rows), sum(r["n"] for r in rows))

    def test_fix_predicts_protect_pass_two_at_chains_level(self):
        rows = {(r["arm"], r["phase"]): r for r in ptr.essays_table(str(X), ["P1", "P2", "R1"], keep_on_read=True)}
        for arm in ("P1", "P2"):
            self.assertEqual(rows[(arm, "pass 2 prime")]["ram"], 3)
            self.assertEqual(rows[(arm, "pass 2 wave")]["ram"], 12)
        self.assertEqual(rows[("R1", "pass 2 prime")]["ram"], 3, "protect off: the fix changes nothing")

    def test_fix_keeps_the_c6_wave_one_in_ram(self):
        for arm in ("P1", "P2"):
            r = ptr.replay(ptr.read_arm(str(X / arm)), protect=True, keep_on_read=True)
            self.assertEqual(r["lost"], [])
            self.assertTrue(all(src == "ram" for _, src in r["warm"]))


if __name__ == "__main__":
    unittest.main()
