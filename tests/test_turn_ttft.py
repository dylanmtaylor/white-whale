"""Turn-TTFT bracket tooling (benchmarks/harness/turn_ttft.py, turn_ttft_report.py, turn_ttft.sh; plan
benchmarks/harness/plans/turn-ttft-bracket.md). CPU only: the classifier on the trimmed think-style-verify fixture
(tests/fixtures/turn_ttft: P1 P2 T1 T2 of benchmarks/results/agents/think-style-verify-20261210, rows and the
restore / prefill log lines only) must reproduce docs/notes/turn-ttft-sub-grid-2026-12-11.md sections 2.1 / 2.2; the
chain re-send runs against the mock engine (benchmarks/harness/mock_engine.py)."""
import _sandbox  # noqa: F401,I001  (first import: the test sandbox, tests/_sandbox.py)
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "benchmarks" / "harness"
FIX = ROOT / "tests" / "fixtures" / "turn_ttft"
sys.path.insert(0, str(HARNESS))
sys.path.insert(0, str(ROOT / "tools"))
import turn_ttft as tt  # noqa: E402
import turn_ttft_report as rep  # noqa: E402
import app_build as ab  # noqa: E402

FULL = {"plan-configurator-state": "621a01bf3ed2614962fc0d78ecef24a45c66031b61f555c961a03a643bfb7f9f",
        "plan-fastapi-review": "78ef2a22c41fc1e8b1523d89e3c843560ddb0852114043f97c4b553dfdf9de46",
        "plan-rust-async": "b175f0f4a3e75903ee47d982c849d827325a2f66175708e1315b2a8d5f7de338",
        "plan-dashboard-spec": "9ca4463c51f788647c4e2a6fe682c755820e510853cc2df1ef68977358653aa9"}  # the 1214 pack
PROJECT = {t["id"]: t["project"] for t in ab.ALL_TASKS}


class Classifier(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [r for n in ("P1", "P2", "T1", "T2") for r in tt.classify_run(FIX / f"{n}.jsonl")]

    def test_reproduces_the_note_decomposition(self):
        rows = self.rows
        self.assertEqual(len(rows), 125)
        st = tt.class_stats(rows)
        self.assertEqual({c: st[c]["n"] for c in ("first", "tool", "user")}, dict(first=16, tool=77, user=32))
        self.assertNotIn("repeat", st)
        self.assertAlmostEqual(st["all"]["ttft_mean"], 1.033, places=3)
        self.assertEqual(round(st["all"]["tail_mean"]), 7518)
        # note 2.1 table: mean / median / p90 TTFT and tail rows per class
        self.assertEqual((round(st["tool"]["ttft_mean"], 3), round(st["tool"]["ttft_median"], 3),
                          st["tool"]["ttft_p90"]), (1.068, 1.23, 1.419))
        self.assertEqual((round(st["tool"]["tail_mean"]), st["tool"]["tail_median"], st["tool"]["tail_p90"]),
                         (7730, 9568, 11666))
        self.assertEqual((round(st["user"]["ttft_mean"], 3), st["user"]["ttft_p90"], st["user"]["tail_p90"]),
                         (1.407, 2.1076, 17674))
        self.assertEqual((round(st["first"]["ttft_mean"], 3), st["first"]["ttft_p90"], st["first"]["tail_p90"]),
                         (0.115, 0.1585, 63))
        self.assertEqual((round(st["all"]["ttft_median"], 3), st["all"]["ttft_p90"], st["all"]["tail_median"],
                          st["all"]["tail_p90"]), (1.249, 1.5532, 9346, 12241))
        # restore kinds from the `prefix grid restore=` lines (note 2.1)
        self.assertEqual(st["all"]["kinds"], dict(grid=11, last_compute=97, last_prefix=16, pow2=1))
        self.assertTrue(all(r["kind_source"] == "log" for r in rows))
        # crossing a chunk multiple: 5 of 77 tool, 7 of 32 user
        self.assertEqual(sum(r["crossing"] for r in rows if r["cls"] == "tool"), 5)
        self.assertEqual(sum(r["crossing"] for r in rows if r["cls"] == "user"), 7)

    def test_reproduces_the_prefill_fit(self):
        ft = tt.fit(self.rows)
        self.assertEqual(ft["n"], 104)
        self.assertAlmostEqual(ft["intercept_s"], 0.316, places=3)
        self.assertAlmostEqual(ft["slope_ms_per_row"], 0.0966, places=4)
        self.assertEqual(round(ft["rows_per_s"], -1), 10350)

    def test_engine_lines_attach_by_time_and_prompt(self):
        r = self.rows[0]
        self.assertEqual((r["prefill_rows"], r["prefill_s"], r["kind"]), (56, 0.089, "last_prefix"))
        self.assertEqual(r["outside_ms"], round(1000 * (0.1562 - 0.089), 1))
        self.assertTrue(all(x["prefill_s"] is not None for x in self.rows))

    def test_format_classes(self):
        txt = tt.format_classes(self.rows)
        self.assertIn("| tool | 77 | 1.068 / 1.230 / 1.419 |", txt)
        self.assertIn("0.316 s + 0.0966 ms/row", txt)

    def test_classes_cli(self):
        r = subprocess.run([sys.executable, "-I", str(HARNESS / "turn_ttft.py"), "classes",
                            *(str(FIX / f"{n}.jsonl") for n in ("P1", "P2", "T1", "T2"))],
                           capture_output=True, text=True, env=_sandbox.env())
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("| all | 125 | 1.033 /", r.stdout)

    def test_request_class_repeat_and_fallback(self):
        self.assertEqual([ab.request_class(t, q) for t, q in ((0, 0), (0, 2), (1, 0))], ["first", "tool", "user"])
        rec = dict(task="plan-rust-async", project="sync-cli-async", rows=[
            dict(turn=0, request=0, prompt_tokens=40000, restored=36864, ttft_s=0.5, began=1.0, end=2.0),
            dict(turn=0, request=1, prompt_tokens=40500, restored=40448, ttft_s=0.05, began=3.0, end=4.0),
            dict(turn=0, request=2, prompt_tokens=41000, restored=38912, ttft_s=0.3, began=5.0, end=6.0,
                 grid_line=dict(kind="turn", tokens=38912, prompt=41000, rows_saved=2048))])
        rows = tt.classify([rec])
        self.assertEqual([r["cls"] for r in rows], ["first", "repeat", "tool"])
        self.assertEqual(rows[2]["prev_last_prefix"], 40448)
        self.assertTrue(rows[2]["fallback"])   # restore=turn below the previous request's last_prefix
        self.assertFalse(rows[1]["fallback"])

    def test_turn_log_lines(self):
        log = ("2026-12-11T10:00:00.100000Z prefix grid restore=turn tokens=45056 prompt=46221 rows_saved=8192\n"
               "2026-12-11T10:00:00.110000Z prefix turn clips=2 prompt=46221 from=36864\n"
               "2026-12-11T10:00:00.120000Z prefix turn clips=1 prompt=47000 from=36864 idle\n"
               "2026-12-11T10:00:00.300000Z prefill tokens=46221 reused=45056 seconds=0.150\n")
        self.assertEqual(ab.grid_lines(log)[0][1:], ("turn", 45056, 46221, 8192, False))
        self.assertEqual([x[1:] for x in ab.clip_lines(log)], [(2, 46221, 36864, False), (1, 47000, 36864, True)])
        t0 = ab.log_epoch("2026-12-11T10:00:00.000000Z")
        recs = [dict(rows=[dict(turn=0, request=1, prompt_tokens=46221, restored=45056, began=t0, ttft_s=0.35)])]
        ab.attach_prefix(recs, log)
        r = recs[0]["rows"][0]
        self.assertEqual(r["grid_line"]["kind"], "turn")
        self.assertEqual(r["clips_line"], dict(clips=2, prompt=46221, start=36864))
        self.assertEqual(r["prefill_line"], dict(tokens=46221, reused=45056, seconds=0.15))

    def test_own_output_restore_kinds(self):
        # WW_IDLE_OWN_OUTPUT / WW_PREFIX_OWN_OUTPUT_KV: the two new labels of the grid line.
        log = ("2026-12-11T10:00:00.100000Z prefix grid restore=own-output-exact tokens=45056 prompt=46221 rows_saved=8192\n"
               "2026-12-11T10:00:00.200000Z prefix grid restore=own-output-kv tokens=46100 prompt=46221 rows_saved=1044\n")
        self.assertEqual([x[1:] for x in ab.grid_lines(log)],
                         [("own-output-exact", 45056, 46221, 8192, False), ("own-output-kv", 46100, 46221, 1044, False)])
        rec = dict(task="plan-rust-async", project="sync-cli-async", rows=[
            dict(turn=0, request=0, prompt_tokens=40000, restored=36864, ttft_s=0.5, began=1.0, end=2.0),
            dict(turn=0, request=1, prompt_tokens=40900, restored=40384, ttft_s=0.1, began=3.0, end=4.0,
                 grid_line=dict(kind="own-output-exact", tokens=40384, prompt=40900, rows_saved=400)),
            dict(turn=1, request=0, prompt_tokens=49000, restored=48950, ttft_s=0.1, began=5.0, end=6.0,
                 grid_line=dict(kind="own-output-kv", tokens=48950, prompt=49000, rows_saved=8000)),
            dict(turn=1, request=1, prompt_tokens=49500, restored=49024, ttft_s=0.2, began=7.0, end=8.0,
                 grid_line=dict(kind="turn", tokens=49024, prompt=49500, rows_saved=100))])
        st = tt.class_stats(tt.classify([rec]))
        self.assertEqual((st["tool"]["own_exact"], st["tool"]["own_kv"], st["tool"]["restored_turn"]), (1, 0, 2))
        self.assertEqual((st["user"]["own_exact"], st["user"]["own_kv"], st["user"]["restored_turn"]), (0, 1, 0))
        self.assertEqual((st["all"]["own_exact"], st["all"]["own_kv"]), (1, 1))
        txt = tt.format_classes(tt.classify([rec]))
        self.assertIn("Own-output exact / KV", txt)
        self.assertIn("| 1 / 1 |", txt)

    def test_metrics_request_row(self):
        m = dict(requests=[dict(prompt_tokens=100, started_at=1000500, prepare_ms=0.8, ttft_ms=40.0,
                                restored_prefix_tokens=64, steps=5),
                           dict(prompt_tokens=100, started_at=1009000, prepare_ms=9.0)])
        self.assertEqual(ab.engine_fields(dict(m1=m, began=1000.4), 100),
                         dict(prepare_ms=0.8, engine_ttft_ms=40.0, engine_restored=64, engine_steps=5))
        self.assertEqual(ab.engine_fields(dict(m1=m, began=1000.4), 101), {})


def turn_row(task, turn, req, prompt, restored, kind=None, rows_saved=0, sha="s", ttft=0.4, began=0.0):
    r = dict(turn=turn, request=req, prompt_tokens=prompt, restored=restored, ttft_s=ttft, sha256=sha, began=began,
             end=began + 1, finish="tool_calls", output_tokens=100)
    if kind:
        r["grid_line"] = dict(kind=kind, tokens=restored, prompt=prompt, rows_saved=rows_saved)
    return r


class Select(unittest.TestCase):
    def test_categories_one_per_task(self):
        recs = [
            dict(task="plan-rust-async", project="sync-cli-async", rows=[
                turn_row("a", 0, 0, 40000, 39936, "last_prefix"),
                turn_row("a", 0, 1, 40400, 39936, "turn", 400, "a1"),
                turn_row("a", 0, 2, 40900, 40384, "turn", 500, "a2"),
                turn_row("a", 1, 0, 49500, 40896, "turn", 9000, "a3")]),
            dict(task="plan-dashboard-spec", project="ops-dashboard", rows=[
                turn_row("b", 0, 0, 39000, 38976, "last_prefix"),
                turn_row("b", 0, 1, 39500, 38976, "turn", 600, "b1"),
                turn_row("b", 1, 0, 45000, 39488, "turn", 6000, "b2")])]
        rows = tt.classify(recs)
        picks = tt.select_turn(rows)
        got = {p["category"]: p["key"] for p in picks}
        self.assertEqual(got["tool"], "plan-dashboard-spec/0.1")   # largest rows saved
        self.assertEqual(got["user"], "plan-dashboard-spec/1.0")   # the only non-crossing user candidate
        self.assertEqual(got["crossing"], "plan-rust-async/1.0")   # 40,900 -> 49,500 crosses 49,152
        self.assertIsNone(got["fallback"])
        self.assertTrue(rows[3]["crossing"])
        self.assertEqual(len({p["key"] for p in picks if p["key"]}), sum(1 for p in picks if p["key"]))

    def test_est_cold_clips_counts_earlier_generation_prompts_in_the_last_chunk(self):
        rows = [dict(key=f"t/{i}", task="t", index=i, prompt=p) for i, p in enumerate((40000, 41200, 42400, 43000))]
        est = tt.est_cold_clips(rows)
        # 43,000: last_compute 36,864; earlier last_prefix 39,936 / 41,152 / 42,368 are >= 1,024 apart -> 3 clips
        self.assertEqual(est["t/3"], 3)
        self.assertEqual(est["t/0"], 0)
        self.assertEqual(tt.est_cold_clips(rows, gap=2048)["t/3"], 2)  # 39,936 then 42,368

    def test_select_cli_writes_picks(self):
        with tempfile.TemporaryDirectory() as d:
            b = Path(d) / "B"
            b.mkdir()
            rec = dict(task="plan-rust-async", project="sync-cli-async", rows=[
                turn_row("a", 0, 0, 40000, 39936, "last_prefix"), turn_row("a", 0, 1, 40400, 39936, "turn", 400, "x")])
            (b / "g1.jsonl").write_text(json.dumps(rec) + "\n")
            r = subprocess.run([sys.executable, "-I", str(HARNESS / "prefix_grid.py"), "select", "--kind", "turn",
                                "--out", d], capture_output=True, text=True, env=_sandbox.env())
            self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
            doc = json.loads((Path(d) / "select-turn.json").read_text())
            self.assertEqual([p["key"] for p in doc["requests"]], ["plan-rust-async/0.1"])
            self.assertEqual(doc["requests"][0]["step"], "g1")
            self.assertIn("user", doc["missing"])


class SelectOwnExact(unittest.TestCase):
    def test_picks_user_then_tool_then_rows_saved(self):
        recs = [
            dict(task="plan-rust-async", project="sync-cli-async", rows=[
                turn_row("a", 0, 0, 40000, 39936, "last_prefix"),
                turn_row("a", 0, 1, 40400, 40384, "own-output-exact", 400, "a1"),
                turn_row("a", 1, 0, 49000, 48960, "own-output-exact", 8500, "a2"),
                turn_row("a", 1, 1, 49300, 49280, "turn", 300, "a3")]),
            dict(task="plan-dashboard-spec", project="ops-dashboard", rows=[
                turn_row("b", 0, 0, 39000, 38976, "last_prefix"),
                turn_row("b", 0, 1, 39500, 39488, "own-output-exact", 500, "b1"),
                turn_row("b", 0, 2, 41000, 40960, "own-output-exact", 1400, "b2")])]
        picks = tt.select_own_exact(tt.classify(recs))
        self.assertEqual([(p["category"], p["key"]) for p in picks],
                         [("user", "plan-rust-async/1.0"), ("tool", "plan-dashboard-spec/0.2"),
                          ("any", "plan-dashboard-spec/0.1")])
        self.assertTrue(all(p["kind"] == "own-output-exact" for p in picks))
        none = tt.select_own_exact(tt.classify(recs[:1])[:1])
        self.assertEqual([p["key"] for p in none], [None, None])

    def test_select_cli_own_exact(self):
        with tempfile.TemporaryDirectory() as d:
            e = Path(d) / "E"
            e.mkdir()
            rec = dict(task="plan-rust-async", project="sync-cli-async", rows=[
                turn_row("a", 0, 0, 40000, 39936, "last_prefix"),
                turn_row("a", 0, 1, 40400, 40384, "own-output-exact", 400, "x")])
            (e / "g1.jsonl").write_text(json.dumps(rec) + "\n")
            out = Path(d) / "select-own-exact.json"
            r = subprocess.run([sys.executable, "-I", str(HARNESS / "turn_ttft.py"), "select", "--kind", "own-exact",
                                "--src", str(e), "--out", str(out)], capture_output=True, text=True, env=_sandbox.env())
            self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
            doc = json.loads(out.read_text())
            self.assertEqual((doc["kind"], [p["key"] for p in doc["requests"]]), ("own-exact", ["plan-rust-async/0.1"]))
            self.assertEqual(doc["missing"], ["user"])


def write_run(d: Path, step: str, settings: dict, tasks: list[tuple[str, list[dict], list[dict]]]):
    """A recorded app_build step: task records (rows), transcripts, summary."""
    (d / f"transcripts-{step}").mkdir(parents=True, exist_ok=True)
    lines = []
    for task, rows, msgs in tasks:
        lines.append(dict(task=task, project=PROJECT[task], client=0, rows=rows, sha256="t-" + task))
        (d / f"transcripts-{step}" / f"{PROJECT[task]}.json").write_text(json.dumps(dict(task=task, messages=msgs)))
    lines.append(dict(summary=True, settings=settings))
    (d / f"{step}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))


class Chain(unittest.TestCase):
    def test_request_construction(self):
        settings = dict(temperature=1.0, seed_base=20261210, max_tokens=8192, thinking="on", effort=None,
                        think_style="none")
        msgs = [dict(role="system", content="s"), dict(role="user", content="u0"),
                dict(role="assistant", content="a0", tool_calls=[dict(id="c")]), dict(role="tool", content="t0"),
                dict(role="assistant", content="a1"), dict(role="user", content="u1"),
                dict(role="assistant", content="a2")]
        rows = [dict(turn=0, request=0, began=10.0, end=20.0, sha256="h0", prompt_tokens=100),
                dict(turn=0, request=1, began=20.6, end=30.0, sha256="h1", prompt_tokens=200),
                dict(turn=1, request=0, began=30.1, end=40.0, sha256="h2", prompt_tokens=300)]
        with tempfile.TemporaryDirectory() as d:
            write_run(Path(d), "t1a", settings, [("plan-rust-async", rows, msgs)])
            recs, st, tdir = tt.load_run(Path(d), "t1a")
            items = tt.chain_items(recs, st, tdir)
            slow = tt.chain_items(recs, st, tdir, min_gap_s=2.0)
        self.assertEqual([it["gap_s"] for it in slow], [0.0, 2.0, 2.0])  # --min-gap: never the first request
        self.assertEqual([it["key"] for it in items], ["plan-rust-async/0.0", "plan-rust-async/0.1",
                                                       "plan-rust-async/1.0"])
        self.assertEqual([len(it["messages"]) for it in items], [2, 4, 6])
        self.assertEqual(items[2]["messages"], msgs[:6])
        self.assertEqual([it["gap_s"] for it in items], [0.0, 0.6, 0.1])
        for it in items:
            seed = ab.request_seed(type("A", (), dict(seed_base=20261210))(), dict(project="sync-cli-async"),
                                   it["turn"], it["request"])
            self.assertEqual(it["extra"], dict(thinking=dict(type="enabled"), temperature=1.0, think_style="none",
                                               seed=seed))
            self.assertEqual(it["max_tokens"], 8192)
        greedy = tt.request_body_extra(dict(settings, temperature=0.0, seed_base=None), "p", 0, 1)
        self.assertEqual(greedy, dict(thinking=dict(type="enabled"), think_style="none"))
        seeded = tt.request_body_extra(dict(settings, temperature=0.0, seed_base=None), "p", 0, 1, 1.0, 7)
        self.assertEqual(seeded, dict(thinking=dict(type="enabled"), temperature=1.0, think_style="none", seed=7))

    def test_run_chain_open_loop(self):
        sent, slept = [], []

        def fake(base, key, messages, max_tokens, model, extra, sampler):
            sent.append((len(messages), extra.get("seed"), max_tokens))
            t = time.time()
            return dict(reasoning="r", content=f"c{len(messages)}", calls=[], usage=dict(
                prompt_tokens=len(messages) * 10, completion_tokens=2, prompt_tokens_details=dict(cached_tokens=0)),
                finish="stop", done=True, first=t, last=t, began=t, end=t, reasoning_deltas=1, content_deltas=1,
                reasoning_end=t, visible_first=t, visible_mark=None, m0=None, m1=None)
        items = [dict(key="plan-rust-async/0.0", task="plan-rust-async", project="sync-cli-async", client=0,
                      think_style=None, index=0, turn=0, request=0, messages=[{}] * 2, extra=dict(seed=1),
                      max_tokens=9, gap_s=0.0, source=dict(sha256="x", prompt_tokens=20)),
                 dict(key="plan-rust-async/0.1", task="plan-rust-async", project="sync-cli-async", client=0,
                      think_style=None, index=1, turn=0, request=1, messages=[{}] * 4, extra=dict(seed=2),
                      max_tokens=9, gap_s=0.5, source=dict(sha256="y", prompt_tokens=41))]
        recs = tt.run_chain(items, "http://x", "", "m", request_fn=fake, sleep=slept.append)
        self.assertEqual(sent, [(2, 1, 9), (4, 2, 9)])
        self.assertEqual(slept, [0.5])
        rows = recs[0]["rows"]
        self.assertEqual([r["prompt_match"] for r in rows], [True, False])
        self.assertEqual(rows[1]["prev_finish"], "stop")
        self.assertEqual(rows[1]["class"], "tool")

    def test_pair(self):
        a = [dict(key="k1", cls="tool", ttft_s=1.0, prompt=10, tail=9000),
             dict(key="k2", cls="user", ttft_s=1.4, prompt=20, tail=10000),
             dict(key="k3", cls="tool", ttft_s=1.0, prompt=30, tail=9000)]
        b = [dict(key="k1", cls="tool", ttft_s=0.4, prompt=10, tail=300),
             dict(key="k2", cls="user", ttft_s=1.2, prompt=20, tail=9000),
             dict(key="k3", cls="tool", ttft_s=0.5, prompt=31, tail=300)]   # prompt differs: not paired
        p = tt.pair(a, b)
        self.assertEqual(p["n"], 2)
        self.assertAlmostEqual(p["mean_delta"], -0.4)
        self.assertAlmostEqual(p["gain_s"], 0.4)
        self.assertEqual(p["per_class"]["tool"]["n"], 1)
        # Per session (task): the session criterion's ΔS.
        a = [dict(key=f"t{i % 2}/0.{i}", cls="tool", ttft_s=1.0, prompt=i, tail=1) for i in range(4)]
        b = [dict(r, ttft_s=0.5 if r["key"].startswith("t0") else 1.25) for r in a]
        ps = tt.pair(a, b)["per_session"]
        self.assertEqual(ps["t0"], dict(n=2, base_sum=2.0, delta_sum=-1.0))
        self.assertEqual(ps["t1"], dict(n=2, base_sum=2.0, delta_sum=0.5))


class ClosedLoop(unittest.TestCase):
    """Session N's closed-loop protocol promoted (plans/turn-ttft-round2.md phase 3): `closed-loop` builds the
    app_build run, `closed-pair` compares two arms per session and gates the mismatching-client cost."""

    def test_argv(self):
        a = SimpleNamespace(base="http://b", model="", tasks="h2", history=40000, user_delay=2.0, resend="drop-reasoning",
                            clients=1, temperature=1.0, seed_base=20261210, transcripts="T", log_cmd="")
        argv = tt.closed_loop_argv(a)
        self.assertEqual(argv[argv.index("--tasks") + 1], "plan-rust-async,plan-dashboard-spec")
        for flag, value in (("--user-delay", "2.0"), ("--resend", "drop-reasoning"), ("--seed-base", "20261210"),
                            ("--temperature", "1.0"), ("--transcripts", "T")):
            self.assertEqual(argv[argv.index(flag) + 1], value)
        a.temperature, a.seed_base = 0.0, None
        self.assertNotIn("--temperature", tt.closed_loop_argv(a))
        r = subprocess.run([sys.executable, "-I", str(HARNESS / "turn_ttft.py"), "closed-loop", "--resend",
                            "space-reasoning", "--dry-run"], capture_output=True, text=True, env=_sandbox.env())
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("--resend space-reasoning", r.stdout)
        self.assertIn("--user-delay 2.0", r.stdout)

    def test_compare_and_gate(self):
        def rows(sums):
            return [dict(key=f"{t}/{i}.0", cls="user" if i else "tool", ttft_s=s / 2, own_wait_ms=w)
                    for t, (s, w) in sums.items() for i in range(2)]
        a = rows({"plan-rust-async": (2.0, None), "plan-dashboard-spec": (3.0, None)})
        b = rows({"plan-rust-async": (2.04, 10.0), "plan-dashboard-spec": (2.5, None)})
        c = tt.closed_compare(a, b)
        self.assertAlmostEqual(c["sessions"]["plan-rust-async"]["delta_s"], 0.04)
        self.assertAlmostEqual(c["sessions"]["plan-dashboard-spec"]["delta_s"], -0.5)
        self.assertAlmostEqual(c["max_session_delta"], 0.04)
        self.assertEqual(c["waits_b"], dict(n=2, sum_ms=20.0, max_ms=10.0))
        self.assertEqual(c["sessions"]["plan-rust-async"]["wait_ms_sum_b"], 20.0)
        self.assertEqual(set(c["a"]), {"tool", "user", "all"})
        self.assertEqual(c["incomplete"], [])
        # Review r3: a failed request (no TTFT) or a missing session is not a pass.
        failed = [dict(r, ttft_s=None) if r["key"] == "plan-rust-async/1.0" else r for r in b]
        self.assertEqual(tt.closed_compare(a, failed)["incomplete"], ["plan-rust-async"])
        self.assertEqual(tt.closed_compare(a, b[:2])["incomplete"], ["plan-dashboard-spec"])
        with tempfile.TemporaryDirectory() as d:
            for name, rs in (("a", a), ("b", b)):
                recs = [dict(task=t, project=PROJECT[t], client=0, rows=[dict(turn=i, request=0, prompt_tokens=100 + i,
                        restored=0, ttft_s=x["ttft_s"], own_output_wait_ms=x["own_wait_ms"]) for i, x in
                        enumerate(r for r in rs if r["key"].startswith(t))]) for t in ("plan-rust-async", "plan-dashboard-spec")]
                Path(d, f"{name}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in recs))
            cmd = [sys.executable, "-I", str(HARNESS / "turn_ttft.py"), "closed-pair", str(Path(d, "a.jsonl")),
                   str(Path(d, "b.jsonl")), "--max-session-delta"]
            r = subprocess.run(cmd + [str(tt.MISMATCH_LIMIT_S)], capture_output=True, text=True, env=_sandbox.env())
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertTrue(json.loads(r.stdout)["gate"]["passed"])
            r = subprocess.run(cmd + ["0.01"], capture_output=True, text=True, env=_sandbox.env())
            self.assertEqual(r.returncode, 5, r.stdout + r.stderr)


class MatchedCriterion(unittest.TestCase):
    """Round 4 (plans/turn-ttft-round2.md section 7): each request of B against the same request of A (same key, same
    prompt length); a diverged request leaves the comparison instead of moving a median."""

    def test_matched_compare(self):
        a = [dict(key="t0/0.0", cls="first", ttft_s=1.0, prompt=100, tail=1),
             dict(key="t0/0.1", cls="tool", ttft_s=0.3, prompt=200, tail=1),
             dict(key="t0/1.0", cls="user", ttft_s=1.4, prompt=300, tail=1),
             dict(key="t0/2.0", cls="user", ttft_s=1.6, prompt=400, tail=1)]
        b = [dict(a[0], ttft_s=1.0), dict(a[1], ttft_s=0.3), dict(a[2], ttft_s=0.25),
             dict(a[3], ttft_s=2.4, prompt=410)]   # turn 2 diverged (another text on B): unmatched
        m = tt.matched_compare(a, b)
        self.assertEqual((m["n"], m["unmatched"]), (3, 1))
        self.assertEqual(m["per_class"]["user"], dict(n=1, median_a=1.4, median_b=0.25, median_delta=-1.15))
        self.assertAlmostEqual(m["per_session"]["t0"]["delta_sum"], -1.15)
        self.assertTrue(m["gate"]["passed"])
        # A matched session over the noise band fails the gate even when the user median gains.
        worse = [dict(b[0], ttft_s=2.0), *b[1:]]
        m = tt.matched_compare(a, worse)
        self.assertEqual(m["sessions_over_noise"], [])
        worse = [dict(b[0], ttft_s=3.0), *b[1:]]
        m = tt.matched_compare(a, worse)
        self.assertEqual((m["sessions_over_noise"], m["gate"]["passed"]), (["t0"], False))
        # No matched user turn: no gain claimed.
        self.assertFalse(tt.matched_compare(a[:2], b[:2])["gate"]["passed"])
        # A user-turn gain whose matched median on B stays above the 0.30 s floor (plan section 7) fails the gate.
        slow = [b[0], b[1], dict(b[2], ttft_s=0.9), b[3]]
        m = tt.matched_compare(a, slow)
        self.assertEqual((m["gate"]["user_gain"], m["gate"]["user_floor"], m["gate"]["passed"]), (True, False, False))
        self.assertTrue(tt.matched_compare(a, slow, floor=1.0)["gate"]["passed"])

    def test_closed_pair_matched_cli_and_planning_tools_halves(self):
        with tempfile.TemporaryDirectory() as d:
            for name, ttft in (("a", 1.0), ("b", 0.25)):
                recs = [dict(task="plan-rust-async", project=PROJECT["plan-rust-async"], client=0,
                             rows=[dict(turn=i, request=0, prompt_tokens=100 + i, restored=0, ttft_s=ttft,
                                        own_output_wait_ms=None) for i in range(2)])]
                Path(d, f"{name}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in recs))
            r = subprocess.run([sys.executable, "-I", str(HARNESS / "turn_ttft.py"), "closed-pair",
                                str(Path(d, "a.jsonl")), str(Path(d, "b.jsonl")), "--matched"],
                               capture_output=True, text=True, env=_sandbox.env())
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            m = json.loads(r.stdout)["matched"]
            self.assertEqual((m["n"], m["unmatched"], m["gate"]["passed"]), (2, 0, True))
        a = SimpleNamespace(base="http://x", model="", tasks="h1t", history=40000, user_delay=2.0, resend="exact",
                            clients=1, temperature=0.0, seed_base=None, transcripts="", log_cmd="")
        argv = tt.closed_loop_argv(a)
        self.assertEqual(argv[argv.index("--tasks") + 1], "plan-configurator-state-tools,plan-fastapi-review-tools")
        for half in ("h1t", "h2t"):
            self.assertTrue(all(t in tt.app_build.TASK_BY_ID for t in tt.CLOSED_TASKS[half].split(",")))


class MockChain(unittest.TestCase):
    """app_build records a run on the mock engine; turn_ttft.py chain replays it (same bodies, same outputs, restored
    from the stored prefixes); resend --expect-cold is cold on a fresh mock and `not cold` on the used one."""

    def start_mock(self, d):
        port_file = Path(d) / f"port-{time.time_ns()}"
        p = subprocess.Popen([sys.executable, "-I", str(HARNESS / "mock_engine.py"), "--key", "mock-key",
                              "--log", str(Path(d) / "mock.log"), "--prefix-dir", str(Path(d) / "pfx"),
                              "--port-file", str(port_file)], env=_sandbox.env())
        self.addCleanup(lambda: (p.kill(), p.wait()))
        for _ in range(100):
            if port_file.exists() and port_file.read_text():
                break
            time.sleep(0.05)
        return f"http://127.0.0.1:{port_file.read_text()}"

    def bodies(self, base):
        return ab.http_json(base, "/mock/requests", "mock-key")["bodies"]

    def test_chain_and_resend_against_the_mock(self):
        with tempfile.TemporaryDirectory() as d:
            base = self.start_mock(d)
            e = dict(_sandbox.env(), WW_API_KEY="mock-key")
            src = Path(d) / "B"
            src.mkdir()
            r = subprocess.run([sys.executable, "-I", str(ROOT / "tools" / "app_build.py"), "--base", base,
                                "--tasks", "plan-rust-async", "--history", "0", "--max-tokens", "16",
                                "--tool-delay", "0", "--temperature", "1", "--seed-base", "5",
                                "--transcripts", str(src / "transcripts-t1a"), "--log-file", str(Path(d) / "mock.log")],
                               capture_output=True, text=True, env=e)
            self.assertEqual(r.returncode, 0, r.stderr)
            (src / "t1a.jsonl").write_text(r.stdout)
            orig = self.bodies(base)
            n = len(orig)
            self.assertGreater(n, 1)
            src_rows = tt.classify_run(src / "t1a.jsonl", Path(d) / "mock.log")
            self.assertEqual(src_rows[0]["cls"], "first")
            self.assertTrue(all(x["prepare_ms"] == 0.5 for x in src_rows))     # /metrics requests[] rows
            self.assertTrue(all(x["prefill_s"] is not None for x in src_rows))
            r = subprocess.run([sys.executable, "-I", str(HARNESS / "prefix_grid.py"), "chain", "--src", str(src),
                                "--step", "t1a", "--base", base, "--log-cmd", f"cat {Path(d) / 'mock.log'}"],
                               capture_output=True, text=True, env=e)
            self.assertEqual(r.returncode, 0, r.stderr)
            again = self.bodies(base)[n:]
            self.assertEqual(again, orig)   # byte-identical bodies: messages, seed, temperature, max_tokens, style
            recs = [json.loads(x) for x in r.stdout.splitlines()]
            summ = recs[-1]
            self.assertTrue(summ["chain"])
            self.assertEqual((summ["requests"], summ["same_as_source"], summ["prompt_mismatches"]), (n, n, []))
            (src / "pair-a.jsonl").write_text(r.stdout)
            rows = tt.classify_run(src / "pair-a.jsonl")
            self.assertTrue(all(x["restored"] > 0 for x in rows))   # every prompt was stored by the recorded run
            self.assertTrue(all(x["sha256"] == x["source_sha256"] for x in rows))
            key = src_rows[-1]["key"]
            out = Path(d) / "resend.json"
            r = subprocess.run([sys.executable, "-I", str(HARNESS / "turn_ttft.py"), "resend", "--src", str(src),
                                "--step", "t1a", "--key", key, "--base", base, "--expect-cold", "--out", str(out)],
                               capture_output=True, text=True, env=e)
            self.assertEqual(r.returncode, 4, r.stdout + r.stderr)
            self.assertEqual(json.loads(out.read_text())["status"], "not cold")
            fresh = self.start_mock(Path(d) / "fresh" if (Path(d) / "fresh").mkdir() is None else d)
            r = subprocess.run([sys.executable, "-I", str(HARNESS / "turn_ttft.py"), "resend", "--src", str(src),
                                "--step", "t1a", "--key", key, "--base", fresh, "--expect-cold", "--out", str(out)],
                               capture_output=True, text=True, env=e)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            x = json.loads(out.read_text())
            self.assertEqual((x["restored"], x["status"], x["temperature"]), (0, "same", 1.0))
            r = subprocess.run([sys.executable, "-I", str(HARNESS / "turn_ttft.py"), "resend", "--src", str(src),
                                "--step", "t1a", "--key", key, "--base", fresh, "--temperature", "1", "--seed", "99",
                                "--prime-prev", "--out", str(out)], capture_output=True, text=True, env=e)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            x = json.loads(out.read_text())
            self.assertEqual((x["seed"], x["status"]), (99, "diff"))
            self.assertEqual(self.bodies(fresh)[-1]["seed"], 99)
            self.assertEqual(self.bodies(fresh)[-2]["max_tokens"], 1)     # --prime-prev sends the previous request


# --------------------------------------------------------------------------------------------- report
def planning_rows(task, cls_ttft, kind, tail, base_prompt=40000, sha="h", t0=0.0):
    """Rows of one planning task: first, two tool continuations, one user turn."""
    rows, p = [], base_prompt
    spec = [(0, 0, "first", 0.11, 32, "last_prefix"), (0, 1, "tool", cls_ttft["tool"], tail, kind),
            (0, 2, "tool", cls_ttft["tool"], tail, kind), (1, 0, "user", cls_ttft["user"], 9000, "last_compute")]
    for i, (turn, req, cls, ttft, tl, k) in enumerate(spec):
        p += 500
        rows.append(dict(turn=turn, request=req, prompt_tokens=p, restored=p - tl, ttft_s=ttft, sha256=f"{sha}{i}",
                         began=t0 + 10 * i, end=t0 + 10 * i + 5, finish="tool_calls", output_tokens=400,
                         batch_steps=100 + i, grid_line=dict(kind=k, tokens=p - tl, prompt=p, rows_saved=0),
                         prefill_line=dict(tokens=p, reused=p - tl, seconds=0.05 + tl * 0.0001)))
    return rows


def write_boot(out: Path, name: str, arm: str, steps: dict[str, list[tuple[str, list[dict]]]], extra_meta=""):
    d = out / name
    d.mkdir(parents=True)
    (d / "meta").write_text(f"arm={arm}\nenv=x\nxid_before=5\nxid_after=5\nfatal=0\n{extra_meta}")
    for step, tasks in steps.items():
        lines = [dict(task=t, project=PROJECT[t], client=0, rows=rows,
                      sha256=FULL.get(t, "x") if step.startswith("g") and arm == "L" else f"{arm}-{t}")
                 for t, rows in tasks]
        lines.append(dict(summary=True, chain=step.startswith("pair"), settings={}))
        (d / f"{step}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    return d


def build_session(out: Path, b_tool=0.4, b_tail=300, pair_gain=0.5, flag_off_ok=True):
    H1, H2 = ["plan-configurator-state", "plan-fastapi-review"], ["plan-rust-async", "plan-dashboard-spec"]
    L = dict(tool=1.07, user=1.4)
    B = dict(tool=b_tool, user=1.07)
    lsteps, bsteps = {}, {}
    for step, half in (("g1", H1), ("g2", H2), ("t1a", H1), ("t1b", H2), ("t2a", H1), ("t2b", H2)):
        lsteps[step] = [(t, planning_rows(t, L, "last_compute", 9500)) for t in half]
        bsteps[step] = [(t, planning_rows(t, B, "turn", b_tail)) for t in half]
    if not flag_off_ok:
        lsteps["g1"] = [(t, rows) for t, rows in lsteps["g1"]]
    write_boot(out, "L", "L", lsteps)
    write_boot(out, "B", "B", bsteps)
    if not flag_off_ok:
        p = out / "L" / "g1.jsonl"
        p.write_text(p.read_text().replace(FULL["plan-configurator-state"], "0" * 64))
    lp = {f"pair-{h}": [(t, planning_rows(t, L, "last_compute", 9500)) for t in half]
          for h, half in (("a", H1), ("b", H2))}
    bp = {f"pair-{h}": [(t, planning_rows(t, dict(tool=1.07 - pair_gain * 4 / 2, user=1.4 - pair_gain), "turn", 300))
                        for t in half] for h, half in (("a", H1), ("b", H2))}
    write_boot(out, "L-pair", "L", lp)
    write_boot(out, "B-pair", "B", bp)
    for i, (arm, ttft) in enumerate((("K", 0.55), ("KL", 0.45))):
        d = write_boot(out, f"{arm}1", arm, {})
        (d / "resend-cold.json").write_text(json.dumps(dict(
            key="plan-rust-async/0.1", restored=0, ttft_s=ttft, sha256="B-s1" if arm == "K" else "L-s1",
            source_sha256="B-s1", status="same", batch_steps=101, source_batch_steps=101, temperature=0,
            prompt=41000, prompt_expected=41000, clips_line=dict(clips=1), grid_line=None)))
    d = write_boot(out, "K2", "K", {})
    (d / "resend-cold.json").write_text(json.dumps(dict(
        key="plan-dashboard-spec/1.0", restored=0, ttft_s=0.6, sha256="B-s3", source_sha256="B-s3", status="same",
        batch_steps=103, source_batch_steps=103, temperature=0, clips_line=dict(clips=2))))
    for arm in ("B", "L"):
        g = out / f"guard-{arm}-c1"
        g.mkdir()
        (g / "guard.meta").write_text("rc=0\nxid_before=5\nxid_after=5\nmem_available_after=100\n")
        (g / "session.json").write_text(json.dumps(dict(prime_result=dict(prime=dict(hashes_ok=True)))))
        (g / "arms.jsonl").write_text(json.dumps(dict(ok=True, hashes_ok=True, xid_before=5, xid_after=5, phases=dict(
            c1=dict(median_up_tok_s=250.0 if arm == "L" else 245.0, step_ms=10.0)))) + "\n")
    (out / "session.meta").write_text("start=2026-12-11T10:00:00\nimage=white-whale:test\n")


class Report(unittest.TestCase):
    def test_prompt_steps_separate_cold_and_restored_prompt_steps(self):
        line = "t prefill-timing pos={} rows={} skip_decoder=false prompt={} reused={} clip=0 total_ms=1\n"
        log = (line.format(0, 12288, 13000, 0) + line.format(12288, 712, 13000, 0)
               + line.format(12928, 72, 13000, 12928) + line.format(0, 500, 501, 0))
        self.assertEqual(rep.prompt_steps(log, 13000, 0), 2)
        self.assertEqual(rep.prompt_steps(log, 13000, None), 1)   # the restored source request
        self.assertIsNone(rep.prompt_steps(log, 999, 0))
        self.assertEqual(rep.decode_steps(20, 7), 13)
        self.assertIsNone(rep.decode_steps(20, None))

    def test_promote_candidate(self):
        with tempfile.TemporaryDirectory() as d:
            build_session(Path(d))
            r = rep.collect(Path(d))
            self.assertTrue(r["gates"]["flag_off"]["ok"], r["gates"]["flag_off"])
            self.assertEqual(r["gates"]["flag_off"]["sha"], "61da3309f2d4")
            self.assertTrue(r["gates"]["cold"]["ok"], r["gates"]["cold"])
            self.assertAlmostEqual(r["pair"]["a"]["gain_s"], 0.625, places=3)  # (0 + 1 + 1 + 0.5) / 4
            a = r["arms"]["B/t1"]
            self.assertEqual((a["tool_rows_median"], a["tool_ttft_median"]), (300, 0.4))
            self.assertEqual(a["turn_share"], 1.0)
            self.assertEqual(r["arms"]["L/t1"]["turn_share"], 0.0)
            self.assertEqual(r["verdict"]["verdict"], "promote candidate", r["verdict"])
            txt = rep.format_report(r)
            self.assertIn("**Verdict: promote candidate**", txt)
            self.assertIn("61da3309f2d4", txt)
            self.assertIn("K − KL cold TTFT: plan-rust-async/0.1 +0.100 s", txt)

    def test_kill_rule(self):
        with tempfile.TemporaryDirectory() as d:
            build_session(Path(d), b_tool=0.9, b_tail=5000, pair_gain=0.05)
            v = rep.collect(Path(d))["verdict"]
            self.assertEqual(v["verdict"], "reject")
            txt = "\n".join(v["reasons"])
            self.assertIn("paired gain", txt)
            self.assertIn("tool recomputed rows median 5000", txt)
            self.assertIn("tool median TTFT 0.9", txt)

    def test_flag_off_hash_stops(self):
        with tempfile.TemporaryDirectory() as d:
            build_session(Path(d), flag_off_ok=False)
            v = rep.collect(Path(d))["verdict"]
            self.assertEqual(v["verdict"], "stop")
            self.assertIn("gate 1", v["reasons"][0])

    def test_cold_identity_and_faults_stop(self):
        with tempfile.TemporaryDirectory() as d:
            build_session(Path(d))
            p = Path(d) / "K2" / "resend-cold.json"
            x = json.loads(p.read_text())
            p.write_text(json.dumps(dict(x, restored=36864)))
            v = rep.collect(Path(d))["verdict"]
            self.assertEqual(v["verdict"], "stop")
            self.assertIn("not cold", v["reasons"][0])
        with tempfile.TemporaryDirectory() as d:
            build_session(Path(d))
            (Path(d) / "B" / "meta").write_text("arm=B\nxid_before=5\nxid_after=6\nfatal=0\n")
            self.assertEqual(rep.collect(Path(d))["verdict"]["verdict"], "stop")

    def test_incomplete_and_cli(self):
        with tempfile.TemporaryDirectory() as d:
            write_boot(Path(d), "L", "L", {"g1": [("plan-rust-async", planning_rows("plan-rust-async",
                                                                                   dict(tool=1.0, user=1.3),
                                                                                   "last_compute", 9000))]})
            r = subprocess.run([sys.executable, "-I", str(HARNESS / "turn_ttft_report.py"), d],
                               capture_output=True, text=True, env=_sandbox.env())
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("verdict: incomplete", r.stdout)
            self.assertTrue((Path(d) / "report.md").exists())
            self.assertTrue(json.loads((Path(d) / "summary.json").read_text())["per_step"])


class Driver(unittest.TestCase):
    def sh(self, *args, **kw):
        e = dict(_sandbox.env(), **kw)
        return subprocess.run(["bash", str(HARNESS / "turn_ttft.sh"), *args], capture_output=True, text=True, env=e)

    def test_syntax_and_dry_run(self):
        self.assertEqual(subprocess.run(["bash", "-n", str(HARNESS / "turn_ttft.sh")]).returncode, 0)
        r = self.sh("--dry-run", "STEP=boot", "ARM=B", "WW_FOO=1", WW_IMAGE="white-whale:test", WW_BENCH_OUT="/tmp/tt")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("WW_PREFIX_TURN_STEPS=1 WW_PREFIX_TURN_MIN_GAP=1024 WW_FOO=1", r.stdout)
        self.assertIn("PRIME=none HOLD=1", r.stdout)
        self.assertIn("WW_PREFILL_TIMING=1", r.stdout)
        r = self.sh("--dry-run", "STEP=t2b", "SET=WW_PREFIX_TURN_MIN_GAP=512")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("--tasks plan-rust-async,plan-dashboard-spec --temperature 1 --seed-base 1000 --history 40000",
                      r.stdout)
        self.assertIn("flip S:WW_PREFIX_TURN_MIN_GAP=512", r.stdout)
        r = self.sh("--dry-run", "STEP=idle1")
        self.assertIn("--history 8000 --tool-delay 0.5", r.stdout)
        self.assertNotIn("40000", r.stdout)
        r = self.sh("--dry-run", "STEP=def2a")
        self.assertIn(f"--tasks {','.join(ab.TASK_IDS[:3])} --clients 2", r.stdout)
        for args in (("STEP=pair", "HALF=a"), ("STEP=cold", "ARM=K", "PICK=1"), ("STEP=seed", "ARM=B"),
                     ("STEP=guard", "ARM=B", "PHASE=prime"), ("STEP=end",), ("STEP=select",), ("STEP=solo2b",)):
            r = self.sh("--dry-run", *args)
            self.assertEqual(r.returncode, 0, (args, r.stderr))
        self.assertIn("PRIME=cold PHASES=needle", self.sh("--dry-run", "STEP=guard", "ARM=B", "PHASE=prime").stdout)

    def test_pair_seed_set_and_min_gap(self):
        r = self.sh("--dry-run", "STEP=pair", "HALF=b", "TSET=t2", "MIN_GAP=2", "SRC=J-B")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("chain --src <WW_BENCH_OUT>/J-B --step t2b --min-gap 2", r.stdout)
        self.assertIn("pair2-b-gap2.jsonl", r.stdout)
        self.assertIn("pair-a.jsonl", self.sh("--dry-run", "STEP=pair", "HALF=a").stdout)
        self.assertNotEqual(self.sh("--dry-run", "STEP=pair", "HALF=a", "TSET=t3").returncode, 0)

    def test_own_output_arms(self):
        # plans/turn-ttft-round2.md phase 2: W (production's schedule), E / Es (exact replay), O (decode-KV snapshot)
        for arm, want in (("W", "WW_PREFIX_TURN_MIN_GAP=1024 PRIME"), ("E", "WW_IDLE_OWN_OUTPUT=1 "),
                          ("Es", "WW_IDLE_OWN_OUTPUT=solo "), ("O", "WW_PREFIX_OWN_OUTPUT_KV=1 ")):
            r = self.sh("--dry-run", "STEP=boot", f"ARM={arm}")
            self.assertEqual(r.returncode, 0, (arm, r.stderr))
            self.assertIn("WW_PREFIX_TURN_STEPS=1 WW_PREFIX_TURN_MIN_GAP=1024", r.stdout)
            self.assertIn(want.split()[0], r.stdout)
        r = self.sh("--dry-run", "STEP=select", "KIND=own-exact")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("select --kind own-exact --src <WW_BENCH_OUT>/E --steps g1,g2", r.stdout)
        self.assertIn("select-own-exact.json", r.stdout)
        r = self.sh("--dry-run", "STEP=cold", "ARM=KE", "PICK=1", "KIND=own-exact")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("WW_IDLE_OWN_OUTPUT=1", r.stdout)
        self.assertNotEqual(self.sh("--dry-run", "STEP=select", "KIND=nope").returncode, 0)
        self.assertEqual(self.sh("--dry-run", "STEP=guard", "ARM=O", "PHASE=c1").returncode, 0)

    def test_c3_runtime_bracket_steps(self):
        # plans/c3-runtime-bracket.md: T 1 C3 steps and RUN= labels for repeated runs on one held boot
        r = self.sh("--dry-run", "STEP=c3t2a", "RUN=G4-1", "TASKS=plan-configurator-state,plan-rust-async",
                    "SET=WW_CONFIDENCE_POLICY=fixed:0.4+survival:0.2/fixed:0.4+survival:0.2")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("--tasks plan-configurator-state,plan-rust-async --clients 3 --temperature 1 --seed-base 1000",
                      r.stdout)
        self.assertIn("flip S:WW_CONFIDENCE_POLICY=fixed:0.4+survival:0.2/fixed:0.4+survival:0.2", r.stdout)
        self.assertIn("transcripts-G4-1", r.stdout)
        self.assertIn("/G4-1.jsonl", r.stdout)
        r = self.sh("--dry-run", "STEP=c3t1b")
        self.assertIn("--tasks plan-rust-async,plan-dashboard-spec --clients 3 --temperature 1 --seed-base 20261210",
                      r.stdout)
        self.assertIn("/c3t1b.jsonl", r.stdout)

    def test_bad_arguments(self):
        for args in (("STEP=nope",), ("STEP=boot",), ("STEP=boot", "ARM=X"), ("STEP=pair",), ("STEP=guard", "ARM=B"),
                     ("STEP=cold", "ARM=K"), ("nope",), ()):
            self.assertNotEqual(self.sh("--dry-run", *args).returncode, 0, args)

    @_sandbox.expect_blocked("docker")
    def test_real_run_requires_the_session_dir(self):
        # refused without touching production: its only command is the read-only docker ps of the last line (ops
        # review pass 4, S3). That docker is the sandbox's deny stub, never the host's (ops review pass 5, I1: this
        # test used to reach the real docker, one branch away from the production checkout's tools/ww up)
        mark = _sandbox.log_size()
        r = self.sh("STEP=g1", WW_IMAGE="white-whale:test")
        self.assertEqual(r.returncode, 2)
        self.assertIn("WW_BENCH_OUT", r.stderr)
        self.assertEqual(r.stdout.strip().splitlines()[-1], "production: DOWN")   # the stub answers nothing
        calls = _sandbox.blocked_since(mark)
        self.assertEqual(calls, ["docker ps -q -f name=^white-whale$"], "only the read-only docker ps")

    def test_warm_bracket_prime_none(self):
        wb = str(HARNESS / "warm_bracket.sh")
        r = subprocess.run(["bash", wb, "--dry-run"], capture_output=True, text=True,
                           env=dict(_sandbox.env(), PRIME="none", HOLD="1", WW_BENCH_OUT="/tmp/tt-hold"))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("held cold boot", r.stdout)
        self.assertIn("/tmp/tt-hold/prefix-scratch", r.stdout)
        r = subprocess.run(["bash", wb, "--dry-run"], capture_output=True, text=True, env=dict(_sandbox.env(), PRIME="none"))
        self.assertNotEqual(r.returncode, 0)
        r = subprocess.run(["bash", wb, "--dry-run", "C"], capture_output=True, text=True,
                           env=dict(_sandbox.env(), PRIME="none", HOLD="1"))
        self.assertNotEqual(r.returncode, 0)


if __name__ == "__main__":
    unittest.main()
