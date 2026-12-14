"""gate_lever_replay.py: synthetic traces with hand-computed answers (lever A exact / probe / unknown rounds, lever B
skip, probe, recovery and lost tokens), the skip state machine against the engine's test script
(src/gate_levers_tests.rs), and the lever fields in confidence_replay's parser and policy check."""
import _sandbox  # noqa: F401,I001  (first import: the test sandbox, tests/_sandbox.py)
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks" / "harness" / "analysis"))
import confidence_replay as cr  # noqa: E402  # type: ignore[import-not-found]
import gate_lever_replay as gl  # noqa: E402  # type: ignore[import-not-found]

POLICY = cr.Policy.parse("fixed:0.4/fixed:0.5")


def line(kept, acc, scores, rnd, source="learned", session=1, sessions=1, step=None, extra=""):
    s = "[" + ", ".join(repr(float(x)) for x in scores) + "]"
    c = "[" + ", ".join(str(x) for x in range(acc + 1)) + "]"
    step = rnd if step is None else step
    return (f"draft-confidence kept={kept} accepted={acc} scores={s} session={session} step={step} round={rnd} "
            f"source={source} width={max(len(scores), 4)} sessions={sessions} solo={int(sessions == 1)} pos={100 + rnd} "
            f"prompt=90 committed={c}{extra}")


LOW = [0.1, 0.2, 0.1, 0.1]
MIN_CHAIN = [
    line(4, 3, [0.9, 0.8, 0.3, 0.2], 0),                # keep 2, acc 2
    line(4, 0, [0.1, 0.9, 0.9, 0.9], 1),                # gated; exact: first draft wrong
    line(4, 2, [0.2, 0.9, 0.9, 0.9], 2),                # gated; exact: two right
    line(0, 0, LOW, 3, extra=" probe_rank=0"),          # gated by the trace itself; probe: first right
    line(0, 0, LOW, 4),                                 # gated, nothing known
]


def rounds_of(lines, phase="c1"):
    rs, _ = cr.read_log(lines)
    for r in rs:
        r.phase = phase
    return rs


class MinChain(unittest.TestCase):
    def test_reference_is_the_policy_replay(self):
        rs = rounds_of(MIN_CHAIN)
        ref = gl.replay(rs, POLICY, "c1")
        self.assertEqual((ref.steps, ref.tokens, ref.rows, ref.gated_solo_rounds), (5, 7, 7, 4))
        trace = cr.replay(rs, POLICY, "c1")
        self.assertEqual((trace.tokens, trace.rows), (ref.tokens, ref.rows))

    def test_first_rate_counts_exact_and_probed_gated_rounds(self):
        self.assertAlmostEqual(gl.first_rate(rounds_of(MIN_CHAIN), POLICY), 2 / 3)

    def test_min_chain_1(self):
        r = gl.replay(rounds_of(MIN_CHAIN), POLICY, "c1", min_chain=1)
        self.assertEqual((r.tokens, r.rows), (9, 11))
        self.assertEqual((r.forced_rounds, r.forced_verified, r.forced_accepted), (4, 4, 2))
        self.assertEqual((r.forced_exact, r.forced_probe, r.forced_unknown), (2, 1, 1))

    def test_min_chain_2_estimates_the_second_probed_draft_with_p(self):
        r = gl.replay(rounds_of(MIN_CHAIN), POLICY, "c1", min_chain=2)
        self.assertAlmostEqual(r.tokens, 3 + 1 + 3 + (2 + 2 / 3) + 1)
        self.assertEqual(r.rows, 15)
        self.assertEqual((r.forced_exact, r.forced_probe, r.forced_unknown), (2, 1, 1))

    def test_multi_session_rounds_are_never_forced(self):
        lines = [line(4, 2, [0.2, 0.9, 0.9, 0.9], 0, session=s, sessions=2, step=0) for s in (1, 2)]
        r = gl.replay(rounds_of(lines), POLICY, "c6", min_chain=2)
        self.assertEqual((r.forced_rounds, r.tokens, r.rows, r.steps), (0, 2, 2, 1))


def skip_trace():
    out = [line(4, 0, LOW, i) for i in range(4)]                  # empty run: skipping after round 3
    for i in range(4, 11):                                        # 7 skipped rounds; round 6 loses 2 drafts
        out.append(line(4, 2, [0.9, 0.9, 0.1, 0.1], i) if i == 6 else line(4, 0, LOW, i))
    out.append(line(4, 3, [0.9, 0.9, 0.9, 0.9], 11))              # the probe accepts: recovery
    out.append(line(3, 3, [], 12, source="lookup"))
    return out


class DraftSkip(unittest.TestCase):
    def test_skip_probe_recovery_and_lost_tokens(self):
        rs = rounds_of(skip_trace())
        ref = gl.replay(rs, POLICY, "c1")
        self.assertEqual((ref.tokens, ref.rows, ref.steps), (21, 22, 13))
        r = gl.replay(rs, POLICY, "c1", skip=True, after=4, probe_every=8)
        self.assertEqual((r.skipped, r.probes, r.recoveries, r.lost), (7, 1, 1, 2))
        self.assertEqual((r.tokens, r.rows), (19, 20))
        cost = cr.Cost(23.03, 1.0)
        pred = gl.predict(r, ref, cost, 2.5)
        step = 23.03 + 1.0 * (20 / 13 - 22 / 13) - 2.5 * 7 / 13
        self.assertAlmostEqual(pred["step_ms"], step)
        self.assertAlmostEqual(pred["delta_pct"], 100 * ((19 / 13 / step) / (21 / 13 / 23.03) - 1))

    def test_a_lookup_hit_recovers(self):
        lines = [line(4, 0, LOW, i) for i in range(4)] + [line(2, 1, [], 4, source="lookup")]
        lines += [line(4, 0, LOW, i) for i in range(5, 8)]
        r = gl.replay(rounds_of(lines), POLICY, "c1", skip=True)
        self.assertEqual((r.recoveries, r.skipped), (1, 0))

    def test_skip_and_min_chain_never_combine_on_a_round(self):
        rs = rounds_of(skip_trace())
        both = gl.replay(rs, POLICY, "c1", min_chain=1, skip=True)
        # With the min chain the gated rounds verify a draft; rounds 0-3 reject it, so the skip still starts.
        self.assertEqual(both.forced_rounds + both.skipped, 4 + 7 + 0)
        self.assertEqual(both.skipped, 7)

    def test_state_machine_matches_the_engine_script(self):
        # src/gate_levers_tests.rs skip_starts_after_k_empty_solo_rounds_and_probes_every_m
        s = gl.SkipState(4, 8)
        for _ in range(4):
            self.assertEqual(s.decide(True), "draft")
            self.assertFalse(s.observe("learned", 0, True))
        self.assertTrue(s.skipping)
        for _ in range(3):
            self.assertEqual([s.decide(True) for _ in range(7)], ["skip"] * 7)
            self.assertEqual(s.decide(True), "probe")
            self.assertFalse(s.observe("learned", 0, True))
        self.assertEqual(s.decide(False), "draft")
        self.assertFalse(s.observe("learned", 0, False))
        self.assertEqual([s.decide(True) for _ in range(8)], ["skip"] * 7 + ["probe"])
        self.assertTrue(s.observe("learned", 2, True))
        self.assertEqual(s.decide(True), "draft")
        self.assertFalse(s.observe("lookup", 0, True))


class Parser(unittest.TestCase):
    def test_lever_fields_parse_and_the_policy_check_accepts_forced_rounds(self):
        lines = [
            line(1, 1, [0.2, 0.9, 0.9, 0.9], 0, extra=" policy=fixed:0.4/fixed:0.5 min_chain=1"),
            line(0, 0, [], 1, source="target", extra=" draft_skip=skip"),
            line(0, 0, LOW, 2, extra=" policy=fixed:0.4/fixed:0.5 draft_skip=probe probe_rank=-1"),
            line(1, 0, LOW, 3, extra=" policy=fixed:0.4/fixed:0.5"),  # kept 1 without min_chain: a mismatch
        ]
        rs, _ = cr.read_log(lines)
        self.assertEqual([r.min_chain for r in rs], [1, 0, 0, 0])
        self.assertEqual([r.draft_skip for r in rs], [None, "skip", "probe", None])
        self.assertEqual([r.probe_rank for r in rs], [None, None, -1, None])
        self.assertEqual(cr.policy_mismatches(rs), (3, 1))
        self.assertEqual(gl.replay(rs, POLICY, "all").traced_levers, 3)

    def test_cli_report(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "trace.log"
            log.write_text("\n".join(MIN_CHAIN + skip_trace()) + "\n")
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(gl.main([str(log), "--step-ms", "15"]), 0)
            self.assertIn("min_chain=1 skip=0", buf.getvalue())
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(gl.main([str(log), "--json", "--config", "1:1", "--cost", "all=15:0.8"]), 0)
            self.assertIn('"min_chain=1 skip=1"', buf.getvalue())
            self.assertIn('"step_ms": 15.0', buf.getvalue())
            with self.assertRaises(SystemExit):
                gl.main([str(log)])  # no step cost


if __name__ == "__main__":
    unittest.main()
