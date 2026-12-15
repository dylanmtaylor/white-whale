"""draft_blend_replay.py: the Python port of `PromptLookup::propose` against the Rust unit-test vectors
(`src/prompt_lookup.rs` tests), a hand-computed blend fixture, and the corpus exactness check (the port walks the r74
trace's 25k rounds exactly).

The corpus is not committed (it holds real Pi agent turns). The corpus test runs only when the file exists: set
`WW_DRAFT_BLEND_CORPUS` to its path (the author's copy is `~/.cache/ds4-pi-captures/draft-blend/corpus.json.xz`);
otherwise the test skips."""
import _sandbox  # noqa: F401,I001  (first import: the test sandbox, tests/_sandbox.py)
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks" / "harness" / "analysis"))
import draft_blend_replay as db  # noqa: E402
sys.path.insert(0, str(ROOT / "tools"))
import ww_env  # noqa: E402

CORPUS_ENV = "WW_DRAFT_BLEND_CORPUS"
CORPUS = Path(ww_env.get(CORPUS_ENV)).expanduser() if ww_env.get(CORPUS_ENV) else \
    ROOT / "benchmarks" / "results" / "agents" / "draft-blend-20261208" / "corpus.json.xz"
TOKENIZER = Path("/mnt/models/dsv41-flash-1214-exl3/tokenizer.json")


def cfg(adaptive, prior="disabled", consensus=None, single=False, extend=False, width=128):
    return db.LookupConfig(max_width=width, adaptive=adaptive, prior_output=prior, single_consensus=single,
                           consensus=consensus, extend_repetition=extend)


def history(prompt, suffix):
    return list(prompt) + [9001] + list(suffix)


def propose(lk, ids, remaining, learned_ready, single_client):
    return lk.propose(ids, len(ids), remaining, learned_ready, single_client)


NO_DECIMALS = db.Decimals(lambda s: None)


class LookupPort(unittest.TestCase):
    def test_lookup_width_tracks_the_contiguous_source_match(self):
        prompt = list(range(260))
        lookup = db.PromptLookup(prompt, cfg(True))
        fixed = db.PromptLookup(prompt, cfg(False))
        end = 100
        for matched, width in [(4, 16), (15, 16), (16, 16), (31, 16), (32, 64), (63, 64), (64, 128), (95, 128)]:
            h = history(prompt, [9000] * 40) + prompt[end - matched:end]
            self.assertEqual(propose(lookup, h, 150, False, True), prompt[end:end + width])
            ready = 0 if matched < 16 else width
            self.assertEqual(propose(lookup, h, 150, True, True), prompt[end:end + ready])
            self.assertEqual(propose(fixed, h, 150, True, True), prompt[end:end + 128])
            self.assertEqual(propose(lookup, h, 3, False, True), prompt[end:end + 3])
        self.assertEqual(propose(lookup, history(prompt, prompt[160:258]), 128, False, True), prompt[258:])
        capped = db.PromptLookup(prompt, cfg(True, width=9))
        self.assertEqual(propose(capped, history(prompt, prompt[:64]), 128, False, True), prompt[64:73])
        off = db.PromptLookup(prompt, cfg(True, width=0))
        self.assertEqual(propose(off, history(prompt, prompt[:64]), 128, False, True), [])

    def test_longest_source_suffix_wins_and_never_crosses_prompt_end(self):
        prompt = [9, 8, 0, 1, 2, 3, 4, 5, 6, 7, 9, 9, 0, 1, 2, 3, 77]
        lookup = db.PromptLookup(prompt, cfg(False))
        self.assertEqual(propose(lookup, history(prompt, [9, 8, 0, 1, 2, 3]), 4, False, True), [4, 5, 6, 7])
        self.assertEqual(propose(lookup, history(prompt, [9, 9, 0, 1, 2, 3]), 128, False, True), [77])
        self.assertEqual(propose(lookup, history(prompt, [101, 102, 103, 104] * 2), 128, False, True), [])
        self.assertEqual(propose(lookup, history(prompt, [1, 2, 3]), 128, False, True), [])
        prompt = list(range(140))
        self.assertEqual(propose(db.PromptLookup(prompt, cfg(False)), history(prompt, [0, 1, 2, 3]), 128, False,
                                 True), list(range(4, 132)))

    def test_generated_lookup_requires_a_previous_matching_suffix(self):
        passage = list(range(1, 33))
        output = passage + [81, 82, 83, 84, 85] + passage
        self.assertEqual(db.prior_output_proposal(output, 5)[0], [81, 82, 83, 84, 85])
        self.assertEqual(db.prior_output_proposal(passage, 16)[0], [])
        self.assertEqual(db.prior_output_proposal([12] * 7, 16)[0], [])
        self.assertEqual(db.prior_output_proposal(output, 0)[0], [])
        prompt = [999] * 32
        ids = prompt + output
        self.assertEqual(propose(db.PromptLookup(prompt, cfg(True)), ids, 5, True, True), [])
        self.assertEqual(propose(db.PromptLookup(prompt, cfg(True, prior="always")), ids, 5, True, True),
                         [81, 82, 83, 84, 85])
        single = db.PromptLookup(prompt, cfg(True, prior="single"))
        self.assertEqual(propose(single, ids, 4, True, True), [81, 82, 83, 84])
        self.assertEqual(propose(single, ids, 4, True, False), [])

    def test_consensus_drafts_from_two_agreeing_continuations(self):
        def block(marker):
            return [20, 21, 22, 23, 24, 25, marker, marker, 7, 8, 9, 10]
        output = block(70) + block(71) + block(72)
        self.assertEqual(db.repeating_output(output, 48, NO_DECIMALS, False), [20, 21, 22, 23, 24, 25])
        self.assertEqual(db.repeating_output(output, 5, NO_DECIMALS, False), [])
        self.assertEqual(db.repeating_output(block(70), 48, NO_DECIMALS, False), [])
        prompt = [9090] * 8
        lookup = db.PromptLookup(prompt, cfg(True, prior="single", consensus=NO_DECIMALS, single=True))
        ids = prompt + output
        self.assertEqual(propose(lookup, ids, 48, True, True), [20, 21, 22, 23, 24, 25])
        self.assertEqual(propose(lookup, ids, 48, True, False), [])
        self.assertEqual(propose(lookup, ids, 5, True, True), [])

    def test_extended_repetition_uses_committed_witnesses(self):
        dec = db.Decimals(lambda s: 3000 + int(s))

        def block(i):
            b = list(range(10, 42))
            b[9], b[11] = 3000 + i, 3200 - i
            return b
        hist = block(0) + block(1) + block(2)
        expected = block(3) + block(4)
        for budget in [6, 32, 33, 47, 63, 64, 128]:
            self.assertEqual(db.repeating_output(hist, budget, dec, True), expected[:min(budget, 64)])
        self.assertEqual(db.repeating_output(hist, 128, dec, False), expected[:32])
        bad = list(hist)
        bad[1] = 7000
        self.assertEqual(db.repeating_output(bad, 128, dec, True), expected[:33])


def tiny_session(rounds):
    prompt = list(range(100, 160))
    out = [500, 501, 502] + list(range(120, 140)) + [777, db.EOS]
    recs = {j: ("learned", len(sc), acc, 1, db.LearnedRound(sc, acc, len(sc), True)) for j, (sc, acc) in rounds.items()}
    return db.Session("t", "t/0", prompt, out, 1 << 20, recs)


class BlendReplay(unittest.TestCase):
    """Hand-computed: prompt 100..159; output 500 501 502 120..139 777 EOS. Learned rounds at output index 0, 8, 16
    (7 proposals each, 7 / 7 / 6 land) and 23 (1 proposal, misses), traced at threshold 0 ('none' policy)."""

    ROUNDS = {0: ([0.9] * 7, 7), 8: ([0.9] * 7, 7), 16: ([0.9] * 7, 6), 23: ([0.1], 0)}

    def sim(self, variant, rounds=None):
        s = tiny_session(rounds or self.ROUNDS)
        lk = db.PromptLookup(s.prompt, db.LookupConfig(consensus=NO_DECIMALS))
        return db.simulate(s, variant, lk, None, db.cr.Policy.parse("none"), 0, solo_default=True)

    def test_today_walks_the_traced_rounds(self):
        st = self.sim("today")
        self.assertEqual(st.rounds, {"learned": 4, "lookup": 0, "target": 0})
        self.assertEqual((st.tokens, st.rows, st.boundary_mismatch, st.lookup_mismatch, st.modelled), (24, 26, 0, 0, 0))

    def test_tail_appends_the_source_continuation_after_a_fully_accepted_draft(self):
        # Draft 501 502 120..124 lands; its last four tokens re-enter the prompt (match 5 >= 4): tail 125..140 (16, the
        # adaptive width below a 32-token match), 125..139 land (15), 140 != 777. One round commits 7 + 15 + 1 tokens.
        for v in ("tail4o", "tail4p"):
            st = self.sim(v)
            self.assertEqual(st.rounds["learned"], 2, v)
            self.assertEqual((st.tail_rounds, st.tail_proposed, st.tail_accepted), (1, 16, 15), v)
            self.assertEqual((st.tokens, st.rows), (24, 26), v)
        # A match of 5 is below the engine threshold (16): no tail, same rounds as today.
        st = self.sim("tail16o")
        self.assertEqual((st.tail_rounds, st.rounds["learned"], st.rows), (0, 4, 26))

    def test_wrong_draft_gets_no_optimistic_tail_and_a_wasted_pessimistic_one(self):
        # Output 500, 120..127, 900 (an edit: the source says 128), 129..139, EOS. Round 0 drafts 9 and lands 8: the
        # ninth draft token is wrong. Optimistic: no tail. Pessimistic: the draft copied the source (128), so its suffix
        # re-enters the prompt and a 16-token tail (129..144) is verified and wasted. Round 9 lands all 9 (129..137)
        # and both rules append 138..153, of which 138 139 land before EOS.
        prompt = list(range(100, 160))
        out = [500] + list(range(120, 128)) + [900] + list(range(129, 140)) + [db.EOS]
        recs = {0: ([0.9] * 9, 8), 9: ([0.9] * 9, 9), 19: ([0.9], 1)}
        s = db.Session("t", "t/1", prompt, out, 1 << 20,
                       {j: ("learned", len(sc), a, 1, db.LearnedRound(sc, a, len(sc), True)) for j, (sc, a) in recs.items()})
        lk = db.PromptLookup(prompt, db.LookupConfig(consensus=NO_DECIMALS))
        run = lambda v: db.simulate(s, v, lk, None, db.cr.Policy.parse("none"), 0, True)  # noqa: E731
        today, o, p = run("today"), run("tail4o"), run("tail4p")
        self.assertEqual((today.tokens, today.rows, today.n_rounds), (21, 10 + 10 + 2, 3))
        self.assertEqual((o.tail_rounds, o.tail_proposed, o.tail_accepted), (1, 16, 2))
        self.assertEqual((p.tail_rounds, p.tail_proposed, p.tail_accepted), (2, 32, 2))
        self.assertEqual((o.tokens, o.n_rounds, o.rows), (21, 2, 10 + 10 + 16))
        self.assertEqual(p.rows, o.rows + 16)

    def test_oracles_bound_the_rules(self):
        today, tail, oracle = self.sim("today"), self.sim("tail4o"), self.sim("oracle_tail")
        self.assertLessEqual(oracle.n_rounds, tail.n_rounds)
        self.assertLessEqual(oracle.rows, today.rows + oracle.tail_accepted)
        self.assertEqual(oracle.tail_proposed, oracle.tail_accepted)

    def test_cost_model_reproduces_the_reference_step(self):
        st = self.sim("today")
        c = db.Cost(23.03, 1.0, 2.5, 1.0)
        p = db.predict(st, st, c)
        self.assertAlmostEqual(p["step_ms"], 23.03, places=6)
        self.assertAlmostEqual(p["delta_pct"], 0.0, places=9)
        fewer = self.sim("tail4o")  # same rows, half the rounds: faster
        self.assertGreater(db.predict(fewer, st, c)["delta_pct"], 0)

    def test_common_random_numbers(self):
        # No prompt overlap: lookup never fires, so `today` and `learned_only` must draw identical rounds.
        s = db.Session("t", "t/2", list(range(100, 160)), list(range(600, 640)) + [db.EOS], 1 << 20, {})
        pool = db.LearnedModel([], {})
        pool.pool = {0: [db.LearnedRound([0.9] * k, k, k, True) for k in range(1, 8)]}
        lk = db.PromptLookup(s.prompt, db.LookupConfig(consensus=NO_DECIMALS))
        a = db.simulate(s, "today", lk, pool, db.cr.Policy.parse("none"), 3, True)
        b = db.simulate(s, "learned_only", lk, pool, db.cr.Policy.parse("none"), 3, True)
        self.assertEqual((a.tokens, a.rows, a.n_rounds), (b.tokens, b.rows, b.n_rounds))
        self.assertEqual(a.modelled, a.rounds["learned"])


def _corpus_skip_reason():
    missing = []
    if not CORPUS.is_file():
        missing.append(f"the draft-blend corpus at {CORPUS} (not committed; set {CORPUS_ENV} to its path, "
                       "e.g. ~/.cache/ds4-pi-captures/draft-blend/corpus.json.xz)")
    if not TOKENIZER.is_file():
        missing.append(f"the checkpoint tokenizer at {TOKENIZER}")
    return "needs " + " and ".join(missing)


@unittest.skipUnless(CORPUS.is_file() and TOKENIZER.is_file(), _corpus_skip_reason())
class CommittedCorpus(unittest.TestCase):
    def test_port_reproduces_the_traced_25k_rounds_and_pi_turns_end_at_eos(self):
        sessions = db.load_corpus([CORPUS])
        pi = [s for s in sessions if s.fixture == "pi"]
        edits = [s for s in sessions if s.fixture == "25k"]
        self.assertEqual((len(pi), len(edits)), (55, 12))
        self.assertTrue(all(s.output[-1] == db.EOS and db.EOS not in s.output[:-1] for s in pi))
        dec = db.decimals_from_tokenizer(TOKENIZER)
        rep = db.run(edits, ["today"], 1, "25k", "none", {}, dec)
        today = rep["25k"]["variants"]["today"]
        self.assertEqual((today["boundary_mismatch"], today["lookup_mismatch"], today["modelled_rounds"]), (0, 0, 0))
        self.assertEqual(today["rounds"], {"learned": 1829, "lookup": 275, "target": 0})


if __name__ == "__main__":
    unittest.main()
