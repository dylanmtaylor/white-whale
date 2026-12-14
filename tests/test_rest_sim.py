"""Retrieval-drafter replay (tools/rest_sim.py) on synthetic token streams: index lookup against brute force,
both proposal policies, the in-context lookup, corpus variants and the combination walk. CPU only, no tokenizer."""
import _sandbox  # noqa: F401,I001  (first import: the test sandbox, tests/_sandbox.py)
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import rest_sim as rs  # noqa: E402  # type: ignore[import-not-found]


def brute_longest(docs, q, p, levels=rs.LEVELS):
    """Longest indexed level L such that q[p-L:p] occurs inside one document (not touching its end)."""
    best = 0
    for L in levels:
        if p < L:
            continue
        want = q[p - L:p]
        if any(d[i:i + L] == want for d in docs for i in range(len(d) - L + 1)):
            best = L
    return best


class IndexTest(unittest.TestCase):
    def test_lookup_matches_brute_force(self):
        rnd = random.Random(7)
        docs = [[rnd.randrange(6) for _ in range(rnd.randrange(20, 80))] for _ in range(6)]
        ix = rs.Index(docs)
        self.assertEqual(len(ix), sum(map(len, docs)))
        for _ in range(5):
            q = [rnd.randrange(6) for _ in range(60)]
            qH = rs.prefix_hashes(q)
            for p in range(1, len(q)):
                L, cands = ix.lookup(qH, p, q)
                self.assertEqual(L, brute_longest(docs, q, p), p)
                for c in cands:  # every candidate really matches and stays inside one document
                    self.assertEqual(ix.toks[c - L:c].tolist(), q[p - L:p])
                    self.assertEqual(ix.doc_end[c - L], ix.doc_end[c - 1])

    def test_ngrams_do_not_cross_documents(self):
        ix = rs.Index([[1, 2], [3, 4, 5]])
        q = [2, 3, 4, 9]
        self.assertEqual(ix.lookup(rs.prefix_hashes(q), 3, q), (0, []))  # 2,3,4 spans the boundary
        q = [3, 4, 5, 1]
        self.assertEqual(ix.lookup(rs.prefix_hashes(q), 3, q)[0], 3)

    def test_continuation_stops_at_document_end(self):
        ix = rs.Index([[1, 2, 3, 4, 5], [1, 2, 3, 7]])
        q = [1, 2, 3, 7, 8]
        L, cands = ix.lookup(rs.prefix_hashes(q), 3, q)
        conts = sorted(ix.continuation(c, 9) for c in cands)
        self.assertEqual(conts, [[4, 5], [7]])


class RetrieveTest(unittest.TestCase):
    def test_longest_match_policy_picks_the_longer_context(self):
        # both documents contain "1 2 3"; the second also matches the token before (9) and continues 4 5 6
        docs = [[0, 1, 2, 3, 7, 7, 7], [9, 1, 2, 3, 4, 5, 6]]
        ix = rs.Index(docs, levels=(3, 4))
        q = [9, 1, 2, 3, 4, 5, 6, 0]
        m, a_long, a_freq = rs.retrieve(ix, rs.prefix_hashes(q), q, 4)
        self.assertEqual(m, 4)
        self.assertEqual(a_long, 3)  # 4 5 6, then the document ends

    def test_frequency_policy_votes(self):
        docs = [[1, 2, 3, 4, 4], [1, 2, 3, 4, 5], [1, 2, 3, 4, 5], [8, 1, 2, 3, 9]]
        ix = rs.Index(docs, levels=(3,))
        q = [8, 1, 2, 3, 4, 5, 0]
        qH = rs.prefix_hashes(q)
        L, cands = ix.lookup(qH, 4, q)
        self.assertEqual(ix.vote(cands, 9), [4, 5])
        m, a_long, a_freq = rs.retrieve(ix, qH, q, 4)
        self.assertEqual(a_freq, 2)
        self.assertEqual(a_long, 0)  # the longest match (8 1 2 3) continues with 9

    def test_accepted_counts_prefix_only(self):
        self.assertEqual(rs.accepted([1, 2, 3], [1, 2, 4]), 2)
        self.assertEqual(rs.accepted([5], [1]), 0)
        self.assertEqual(rs.accepted([1, 2, 3], [1, 2]), 2)


class ContextTest(unittest.TestCase):
    def test_in_context_needs_sixteen_tokens(self):
        rep = list(range(100, 140))
        S = [1] * 3 + rep + [2] * 5 + rep
        ctx = rs.Context(S)
        start2 = 3 + len(rep) + 5
        self.assertIsNone(ctx.accepted(start2 + 10))  # only 10 tokens of the repeat seen
        a = ctx.accepted(start2 + 16)
        self.assertEqual(a, 16)  # match 16 -> width 16, all accepted
        self.assertIsNone(rs.Context(list(range(50))).accepted(30))


def fake_run(arm, task, T, pieces, set_="planning", h=None):
    return dict(arm=arm, task=task, T=T, set=set_, pieces=pieces, hash=h or f"{arm}-{task}", dir="d")


class CorpusTest(unittest.TestCase):
    def setUp(self):
        self.runs = [
            fake_run("q", "a", 1, [["think", 0, [1]]]), fake_run("q", "b", 1, [["think", 0, [2]]]),
            fake_run("o1", "a", 0, [["think", 0, [3]]]), fake_run("o1", "b", 0, [["think", 0, [4]]]),
            fake_run("o2", "a", 1, [["think", 0, [5]]]), fake_run("o2", "c", 1, [["think", 0, [6]]], "default"),
            fake_run("dup", "b", 1, [["think", 0, [2]]], h="q-b"),  # identical text to the query run's task b
        ]

    def names(self, variant):
        return sorted(f"{r['arm']}/{r['task']}" for r in rs.corpus_runs(self.runs, "q", "a", variant))

    def test_variants(self):
        self.assertEqual(self.names("cross"), ["o1/b", "o2/c"])
        self.assertEqual(self.names("otherset"), ["o2/c"])
        self.assertEqual(self.names("same-otherT"), ["o1/a", "o1/b", "o2/c"])
        self.assertEqual(self.names("same-all"), ["o1/a", "o1/b", "o2/a", "o2/c"])
        self.assertEqual(self.names("cross@0"), [])

    def test_split_transcript_skips_history(self):
        doc = dict(task="t", messages=[
            dict(role="system", content="sys"), dict(role="user", content="old"),
            dict(role="assistant", content="hist", reasoning_content="hthink"),
            dict(role="user", content="Next task, a new project. Build it."),
            dict(role="assistant", content="ok", reasoning_content="think",
                 tool_calls=[dict(function=dict(name="write_file", arguments="{}"))]),
            dict(role="tool", content="done"), dict(role="assistant", content="end")])
        pieces = rs.split_transcript(doc, "Build it.")
        gen = [(k, r, t) for k, r, t in pieces if k != "ctx"]
        self.assertEqual(gen, [("think", 0, "think"), ("visible", 0, "ok"), ("visible", 0, "write_file {}"),
                               ("visible", 1, "end")])
        self.assertIn(["ctx", -1, "hthink\nhist"], pieces)


class WalkTest(unittest.TestCase):
    def test_calibration_reproduces_the_measured_rate(self):
        rows = [(0, "think", 0, 0, 0, -1)] * 1000
        segs = rs.segments_of(rows)
        d, over = rs.calibrate(segs, 1.8)
        t, s, _, _ = rs.walk(segs, d)
        self.assertAlmostEqual(t / s, 2.8, delta=0.02)
        self.assertIsNone(over)

    def test_oracle_rule_uses_retrieval_only_when_it_lands_two(self):
        # every position: match 8, retrieval accepts 4 -> each step advances 5
        rows = [(0, "think", 8, 4, 1, -1)] * 100
        segs = rs.segments_of(rows)
        t, s, rsteps, _ = rs.walk(segs, 1.0, "oracle", 9, "long", 4)
        self.assertEqual((t, s, rsteps), (100, 20, 20))
        t, s, rsteps, _ = rs.walk(segs, 1.0, "oracle", 9, "freq", 4)  # freq accepts 1 < 2: DSpark steps
        self.assertEqual(rsteps, 0)
        t, s, rsteps, _ = rs.walk(segs, 1.0, "match", 9, "freq", 4)  # no oracle: retrieval, 2 tokens a step
        self.assertEqual((s, rsteps), (50, 50))
        t, s, rsteps, _ = rs.walk(segs, 1.0, "match", 9, "long", 16)  # below the minimum match
        self.assertEqual(rsteps, 0)

    def test_in_context_lookup_has_priority(self):
        rows = [(0, "think", 8, 4, 4, 9)] * 100
        t, s, rsteps, csteps = rs.walk(rs.segments_of(rows), 1.0, "oracle")
        self.assertEqual((rsteps, csteps, s), (0, 10, 10))

    def test_combined_gain(self):
        rows = [(0, "think", 8, 4, 4, -1)] * 500 + [(1, "think", 0, 0, 0, -1)] * 500
        q = dict(acc=1.0, step_ms=10.0)
        segs = rs.segments_of(rows)
        d, _ = rs.calibrate(segs, 1.0)
        c = rs.combined(segs, d, q, "oracle", 4, 9, "long")
        self.assertGreater(c["gain"], 0.3)
        self.assertAlmostEqual(c["base_tokens_per_step"], 2.0, delta=0.02)


if __name__ == "__main__":
    unittest.main()
