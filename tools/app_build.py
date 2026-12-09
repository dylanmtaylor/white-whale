#!/usr/bin/env python3
"""App-building agent fixture: deterministic multi-turn coding-agent sessions (plan with thinking, then write files),
for measuring decode speed on the text an app-building agent actually produces (planning, thinking, code, tool calls).

Each task is a 3-4 turn conversation against the OpenAI chat route with three function tools (write_file, read_file,
run). The model plans (thinking on: the engine default) and writes files; the driver answers every tool call with a
canned result (file written, canned install/test output), so the transcript grows like a real agent session. Greedy
(temperature 0), so every task's output hash is an identity gate. History is replayed with the driver's own tool-call
ids (never the server's), so the prompts of a rerun are byte-identical and the prefix tier restores them.

Records (JSONL on stdout): one per task, then one summary record (`"summary": true`):
  task, wall_s, requests, output_tokens, reasoning_tokens, thinking_share, decode_tok_s, sha256, t0/t1 (epoch),
  metrics_delta (batch_steps, requests_started, prefix_reused_tokens), tokens_per_step, spec (learned/lookup rounds,
  proposed, accepted, from the engine's per-request `speculative source=...` log lines when --log-cmd/--log-file is
  given), accepted_per_step, proposed_per_step, rows (per request); with an engine booted with WW_SPEC_PROBE=1 (C1
  only) also probe (`/metrics` spec_probe deltas) and probe_rates (p, q, gated share of solo steps and decode time,
  modelled tree (2) phase gain at 0.75 / 1.5 ms per row); with WW_TREE_LOWCONF on (C1) tree (`/metrics` spec_tree
  deltas) and tree_rates (fired share of gated rounds, root/child hit rates, extra tokens per tree round and their
  share of the output).
benchmarks/harness/warm_bracket.py runs it as the `app` phase (PHASES=...,app) and parses the log itself.

  python3 tools/app_build.py                              # C1, all tasks, production server ($WW_BASE / :8001)
  python3 tools/app_build.py --tasks fastapi-todo,rust-cli --max-tokens 768
  python3 tools/app_build.py --log-cmd 'docker logs -t --since {since} white-whale-bench'   # + accepted/proposed
  python3 tools/app_build.py --clients 6                  # C6: six concurrent sessions (tasks, then variants)
"""
import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any
from urllib.request import Request, urlopen

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # tools/ww_env.py, also under python3 -I
import ww_env  # noqa: E402  (WW_BASE / WW_PORT / WW_MODEL_ID / key resolution)

VERSION = 1
SYSTEM = """You are a coding agent working inside a sandboxed workspace at /work/{project}. You build complete, \
working applications for the user.

How you work:
- Before writing code, think through the requirements, choose the architecture, and decide the file layout and the \
order in which you will create the files.
- Create or replace files with the write_file tool. Always write the complete file content; never use placeholders \
such as "rest unchanged".
- Use the run tool to install dependencies, build, and run tests. Read its output carefully and fix what fails.
- Use read_file only for files you have not written yourself in this session.
- Keep explanations to the user short: what you did, and what remains.
- Prefer small, well-named modules, typed interfaces, and tests for the core logic.

Environment: Linux, Node 22, Python 3.12, Rust 1.89, git. Network access for package managers is available."""

TOOLS = [
    {"type": "function", "function": {
        "name": "write_file", "description": "Create or overwrite a file in the workspace with the given content.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Path relative to the workspace root"},
            "content": {"type": "string", "description": "The complete file content"}},
            "required": ["path", "content"]}}},
    {"type": "function", "function": {
        "name": "read_file", "description": "Read a file from the workspace.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "run", "description": "Run a shell command in the workspace root and return its combined output.",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
]

# Tasks: realistic app-building requests. `turns` are the user messages; `tests` the canned output of build/test
# commands per turn (the last entry repeats); `install` the canned output of install commands.
TASKS: list[dict[str, Any]] = [
    dict(id="threejs-configurator", project="configurator", install="added 214 packages, audited 215 packages in 6s",
         turns=[
             "Build a product configurator web app with Vite and Three.js (TypeScript). It shows a 3D model of a "
             "sneaker built from primitives (sole, upper, laces, logo), lets the user pick colours for each part from "
             "a palette panel, rotate and zoom with OrbitControls, switch between three material finishes (matte, "
             "glossy, metallic), and shows a running price that depends on the options. First plan the app: the "
             "modules, the state model, how the UI talks to the scene, and the file layout. Then create the project "
             "scaffold (package.json, tsconfig.json, vite.config.ts, index.html).",
             "Now implement the scene (src/scene.ts), the sneaker model built from primitives (src/model.ts), the "
             "options and price state (src/state.ts) and the palette panel UI (src/ui.ts), and wire them together in "
             "src/main.ts. Keep the price rules in one table.",
             "I ran the build and got this:\n\nsrc/ui.ts:41:17 - error TS2345: Argument of type 'string | undefined' "
             "is not assignable to parameter of type 'string'.\nsrc/state.ts:12:3 - error TS2322: Type '\"chrome\"' "
             "is not assignable to type 'Finish'.\nFound 2 errors in 2 files.\n\nFix both errors, then add a "
             "'share' button that encodes the current configuration in the URL hash and restores it on load.",
         ],
         tests=["vite v6.0.7 building for production...\nsrc/ui.ts:41:17 - error TS2345: Argument of type 'string | "
                "undefined' is not assignable to parameter of type 'string'.\nFound 1 error.",
                "vite v6.0.7 building for production...\n✓ 18 modules transformed.\ndist/index.html  0.46 kB\n"
                "dist/assets/index-4f2a.js  612.31 kB │ gzip: 158.02 kB\n✓ built in 2.41s"]),
    dict(id="fastapi-todo", project="todo-api", install="Successfully installed fastapi-0.115.6 uvicorn-0.34.0 "
         "pydantic-2.10.4 httpx-0.28.1 pytest-8.3.4",
         turns=[
             "Build a todo REST API with FastAPI and SQLite (the standard library sqlite3 module, no ORM). Todos have "
             "an id, title, optional notes, a due date, a priority from 1 to 5, a done flag, and tags. Endpoints: "
             "create, list with filters (done, tag, due before) and pagination, get, partial update, delete, and a "
             "bulk 'complete' endpoint. Plan the app first: the schema, the repository layer, validation, error "
             "handling and the test strategy. Then write requirements.txt and the database module.",
             "Implement the Pydantic models, the repository functions, and the FastAPI routes, plus pytest tests "
             "for every endpoint using TestClient and a temporary database file.",
             "Here is the test run:\n\n____ test_list_filters_by_tag ____\n    assert [t['title'] for t in r.json()] "
             "== ['buy milk']\nE   AssertionError: assert ['buy milk', 'buy milk'] == ['buy milk']\n"
             "FAILED tests/test_api.py::test_list_filters_by_tag\n1 failed, 13 passed in 0.84s\n\n"
             "Fix the duplicate rows and add a test that would have caught it.",
             "Add an /export endpoint that returns all todos as CSV, and an /import endpoint that accepts the same "
             "CSV and upserts by id. Include tests for both.",
         ],
         tests=["============ 1 failed, 13 passed in 0.84s ============",
                "============ 16 passed in 0.91s ============"]),
    dict(id="rust-cli", project="ledger-cli", install="    Updating crates.io index\n     Locking 38 packages",
         turns=[
             "Write a Rust command-line tool `ledger` with clap (derive) and serde. It keeps a personal expense "
             "ledger in a JSON file: `ledger add <amount> <category> [--note] [--date]`, `ledger list [--month] "
             "[--category]`, `ledger report --month` (totals per category, sorted, with percentages), and `ledger "
             "budget set <category> <amount>` with warnings when a month exceeds a budget. Plan the crate first: "
             "modules, data types, error handling (thiserror), and how dates and money are represented. Then write "
             "Cargo.toml and src/main.rs with the clap definitions.",
             "Implement the storage module (atomic writes to the JSON file), the ledger logic and the report "
             "formatting as a table. Add unit tests for the report totals and the budget warnings.",
             "cargo test says:\n\nerror[E0502]: cannot borrow `self.entries` as mutable because it is also borrowed "
             "as immutable\n  --> src/ledger.rs:58:9\n\nand one test failure in report::tests::percentages_sum_to_100 "
             "(left: 99.99, right: 100.0). Fix both. Represent money as integer cents if you are not already.",
         ],
         tests=["error[E0502]: cannot borrow `self.entries` as mutable because it is also borrowed as immutable\n"
                "  --> src/ledger.rs:58:9\nerror: could not compile `ledger` due to 1 previous error",
                "running 9 tests\n.........\ntest result: ok. 9 passed; 0 failed; 0 ignored; finished in 0.01s"]),
    dict(id="nextjs-dashboard", project="sales-dashboard", install="added 331 packages in 11s",
         turns=[
             "Create a sales dashboard page in an existing Next.js 15 app (App Router, TypeScript, Tailwind). The "
             "page /dashboard shows four KPI cards (revenue, orders, average order value, refund rate) with the "
             "change against the previous period, a line chart of daily revenue, a bar chart of revenue by region "
             "and a sortable table of the top 20 products, using recharts. Data comes from a route handler "
             "/api/sales?from&to that aggregates a JSON fixture. Plan the components, the data flow (server vs "
             "client components), the aggregation functions and the file layout first, then write the route "
             "handler and the aggregation module.",
             "Implement the dashboard page, the KPI card, the two chart components and the sortable table, with a "
             "date-range picker that refetches. Add unit tests for the aggregation functions with vitest.",
             "npm run build fails:\n\nError: Hydration failed because the server rendered text didn't match the "
             "client. Text content: \"Dec 9\" vs \"Dec 8\"\n  at RevenueChart (app/dashboard/revenue-chart.tsx)\n\n"
             "and vitest reports aggregate.test.ts > refundRate: expected 0.042 to be 0.04. Fix both.",
         ],
         tests=["Error: Hydration failed because the server rendered text didn't match the client.",
                "✓ Compiled successfully\n✓ Generating static pages (6/6)\nRoute (app)  Size  First Load JS\n"
                "○ /dashboard  98.4 kB  201 kB\n Test Files  2 passed (2)\n      Tests  11 passed (11)"]),
    dict(id="pandas-pipeline", project="taxi-pipeline", install="Successfully installed pandas-2.2.3 pyarrow-18.1.0 "
         "pytest-8.3.4",
         turns=[
             "Build a Python data pipeline with pandas for monthly taxi trip CSV files (columns: pickup_datetime, "
             "dropoff_datetime, passenger_count, trip_distance, pickup_zone, dropoff_zone, fare_amount, tip_amount, "
             "payment_type). Steps: load and validate the schema, clean (drop impossible trips, negative fares, "
             "durations over 6 hours), derive features (duration, speed, hour, weekday, tip percentage), aggregate "
             "per zone and hour, and write Parquet outputs plus a short Markdown summary report. Plan the stages, "
             "the validation rules, the module layout and the tests first. Then write pyproject.toml and the "
             "loading/validation module.",
             "Implement the cleaning, feature and aggregation stages and a CLI entry point "
             "(python -m pipeline run --input ... --output ...). Write pytest tests with a small synthetic frame.",
             "The run on the real file crashed:\n\nKeyError: 'tip_amount'\n  File \"pipeline/features.py\", line 31\n\n"
             "The January file names the column 'tip'. Make the loader accept known column aliases, report which "
             "were renamed, and add a test for it.",
         ],
         tests=["E   KeyError: 'tip_amount'\n1 failed, 7 passed in 1.12s",
                "============ 9 passed in 1.07s ============"]),
]
TASK_IDS = [t["id"] for t in TASKS]
TASK_BY_ID = {t["id"]: t for t in TASKS}
# Thinking-token counter for servers whose usage lacks reasoning_tokens (set by main from --tokenizer, if loadable).
COUNT_TOKENS = None
TEST_WORDS = re.compile(r"\b(test|pytest|vitest|build|tsc|cargo (check|test|build|run)|npm run|python -m)\b")
SPEC_RE = re.compile(r"speculative source=(learned|lookup) rounds=(\d+) proposed=(\d+) accepted=(\d+)")
TS_RE = re.compile(r"^(\d{4}-\d\d-\d\dT[\d:.]+(?:Z|[+-]\d\d:\d\d)?)\s")
METRIC_KEYS = ("batch_steps", "requests_started", "prefix_reused_tokens")
# `/metrics` `spec_probe` (engine booted with WW_SPEC_PROBE=1; docs/notes/tree-speculation-lowconf-2026-12-09.md):
# cumulative counters over solo decode steps; the two lists are 10 buckets of the gate's first-position score.
PROBE_KEYS = ("steps_gated", "steps_drafted", "steps_other", "drafted_proposed", "drafted_accepted", "gated_top1_hit",
              "gated_top2_hit", "gated_top4_hit", "gated_time_ms", "drafted_time_ms", "other_time_ms", "probe_ms",
              "committed_prob_sum")
PROBE_LISTS = ("confidence_hist", "confidence_top1_hit")
# `/metrics` `spec_tree` (WW_TREE_LOWCONF, runtime-switchable; docs/notes/tree-speculation-lowconf-2026-12-09.md
# section 8): cumulative counters of tree rounds (fired), root hits on candidate 1 / 2 / later, depth-2 child hits,
# tokens committed beyond the gated step's one, extra verify rows, gated rounds left single-row, drafting host time.
TREE_KEYS = ("fired", "root_hit_c1", "root_hit_c2", "root_hit_later", "child_hit", "tokens_committed_extra",
             "rows_extra", "skipped_parity", "skipped_other", "draft_ms")
# Row costs (ms per extra verify row) the tree model is evaluated at (the note's 0.75 / 1.5 ms bracket at ~50k).
ROW_MS = (0.75, 1.5)
GO_GAIN = 0.15


# ------------------------------------------------------------------------------------------------- conversation
def job_name(rec):
    """Task id, plus @project for a C6 variant."""
    return rec["task"] if rec["project"] == TASK_BY_ID[rec["task"]]["project"] else f"{rec['task']}@{rec['project']}"


def variant(task, v):
    """Variant v > 0 (C6 with more clients than tasks): a distinct project name, so the sessions share no prompt."""
    return task if not v else dict(task, project=f"{task['project']}-{v + 1}")


def tool_result(task, turn, name, args, runs):
    """The canned result of one tool call; `runs` counts this turn's build/test commands so far."""
    if name == "write_file":
        path = args.get("path") if isinstance(args, dict) else None
        size = len(args.get("content") or "") if isinstance(args, dict) else 0
        return f"ok: wrote {size} bytes to {path}" if path else "error: missing path"
    if name == "read_file":
        return f"error: {args.get('path') if isinstance(args, dict) else '?'}: no such file or directory"
    if name == "run":
        cmd = (args.get("command") if isinstance(args, dict) else "") or ""
        if "install" in cmd or cmd.startswith(("pip ", "npm i", "cargo add", "cargo fetch")):
            return task["install"]
        if TEST_WORDS.search(cmd):
            # the first build/test of turns 0-1 fails, every later one passes (the last entry repeats)
            tests = task["tests"]
            return tests[min(runs + max(turn - 1, 0), len(tests) - 1)]
        return ""
    return f"error: unknown tool {name}"


def parse_args(raw):
    try:
        return json.loads(raw) if isinstance(raw, str) else raw
    except ValueError:
        return None


# ------------------------------------------------------------------------------------------------------- stream
def read_stream(lines) -> dict[str, Any]:
    """Parse an OpenAI chat-completions SSE stream (iterable of bytes lines, with the arrival time of each).
    Returns reasoning, content, tool calls (name, arguments, server id), usage, finish, delta counts and times."""
    # Typed accumulators; `out` gets the joined values at the end.
    reasoning: list[str] = []
    content: list[str] = []
    calls: dict[int, dict[str, Any]] = {}
    reasoning_deltas = content_deltas = 0
    out: dict[str, Any] = dict(usage=None, finish=None, done=False, first=None, last=None, reasoning_end=None)
    for line, t in lines:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            out["done"] = True
            break
        event = json.loads(data)
        if event.get("error"):
            raise RuntimeError(f"stream error: {event['error']!r}")
        out["usage"] = event.get("usage") or out["usage"]
        for choice in event.get("choices", []):
            delta = choice.get("delta") or {}
            out["finish"] = choice.get("finish_reason") or out["finish"]
            thought = delta.get("reasoning_content") or delta.get("reasoning")
            if thought:
                reasoning.append(thought)
                reasoning_deltas += 1
                out["reasoning_end"] = t
            if delta.get("content"):
                content.append(delta["content"])
                content_deltas += 1
            for c in delta.get("tool_calls") or []:
                slot = calls.setdefault(c.get("index", 0), {"name": "", "arguments": "", "id": None})
                fn = c.get("function") or {}
                slot["name"] += fn.get("name") or ""
                args = fn.get("arguments")
                slot["arguments"] += args if isinstance(args, str) else json.dumps(args) if args is not None else ""
                slot["id"] = slot["id"] or c.get("id")
            if thought or delta.get("content") or delta.get("tool_calls"):
                out["first"] = out["first"] or t
                out["last"] = t
    return dict(reasoning="".join(reasoning), content="".join(content), calls=[calls[k] for k in sorted(calls)],
                usage=out["usage"], finish=out["finish"], done=out["done"], first=out["first"], last=out["last"],
                reasoning_deltas=reasoning_deltas, content_deltas=content_deltas, reasoning_end=out["reasoning_end"])


def output_digest(outputs):
    """sha256 over the model-generated part of a task (per request: reasoning, content, tool names and arguments),
    canonical JSON; server ids and timing are excluded."""
    canon = [[o["reasoning"], o["content"], [[c["name"], c["arguments"]] for c in o["calls"]]] for o in outputs]
    return hashlib.sha256(json.dumps(canon, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def http_json(base, path, key, body=None, timeout=60):
    data = None if body is None else json.dumps(body).encode()
    req = Request(base.rstrip("/") + path, data=data,
                  headers={**ww_env.auth_headers(key), "Content-Type": "application/json"})
    with urlopen(req, timeout=timeout) as r:
        return json.load(r)


def metrics(base, key):
    """The engine's JSON /metrics, or None (another server, or /metrics unavailable)."""
    try:
        m = http_json(base, "/metrics", key, timeout=10)
        return m if isinstance(m, dict) else None
    except (OSError, ValueError):
        return None


def metrics_delta(before, after):
    if not before or not after:
        return None
    return {k: after[k] - before[k] for k in METRIC_KEYS if isinstance(after.get(k), (int, float))
            and isinstance(before.get(k), (int, float))}


def probe_delta(before, after):
    """`spec_probe` counter deltas (lists element-wise) between two /metrics samples, or None when either sample has
    no probe block (engine not booted with WW_SPEC_PROBE=1)."""
    a, b = (before or {}).get("spec_probe"), (after or {}).get("spec_probe")
    if not isinstance(a, dict) or not isinstance(b, dict):
        return None
    out: dict[str, Any] = {k: b.get(k, 0) - a.get(k, 0) for k in PROBE_KEYS}
    for k in PROBE_LISTS:
        la, lb = a.get(k) or [], b.get(k) or []
        out[k] = [y - (la[i] if i < len(la) else 0) for i, y in enumerate(lb)]
    return out


def probe_from_flat(delta):
    """The probe counters from a flattened /metrics delta (warm_bracket: `spec_probe.steps_gated`,
    `spec_probe.confidence_hist.3`, ...), or None without them."""
    if not isinstance(delta, dict) or "spec_probe.steps_gated" not in delta:
        return None
    out: dict[str, Any] = {k: delta.get(f"spec_probe.{k}", 0) for k in PROBE_KEYS}
    for k in PROBE_LISTS:
        out[k] = [delta.get(f"spec_probe.{k}.{i}", 0) for i in range(10)]
    return out


def probe_add(parts):
    """Sum of probe deltas (None entries skipped); None when there is none."""
    parts = [x for x in parts if x]
    if not parts:
        return None
    out: dict[str, Any] = {k: sum(x.get(k, 0) for x in parts) for k in PROBE_KEYS}
    for k in PROBE_LISTS:
        n = max(len(x.get(k) or []) for x in parts)
        out[k] = [sum((x.get(k) or [])[i] if i < len(x.get(k) or []) else 0 for x in parts) for i in range(n)]
    return out


def tree_delta(before, after):
    """`spec_tree` counter deltas between two /metrics samples, or None when either sample has no tree block (the
    tree was never on)."""
    a, b = (before or {}).get("spec_tree"), (after or {}).get("spec_tree")
    if not isinstance(a, dict) or not isinstance(b, dict):
        return None
    return {k: b.get(k, 0) - a.get(k, 0) for k in TREE_KEYS}


def tree_from_flat(delta):
    """The tree counters from a flattened /metrics delta (warm_bracket: `spec_tree.fired`, ...), or None."""
    if not isinstance(delta, dict) or "spec_tree.fired" not in delta:
        return None
    return {k: delta.get(f"spec_tree.{k}", 0) for k in TREE_KEYS}


def tree_add(parts):
    """Sum of tree deltas (None entries skipped); None when there is none."""
    parts = [x for x in parts if x]
    if not parts:
        return None
    return {k: sum(x.get(k, 0) for x in parts) for k in TREE_KEYS}


def tree_rates(d, output_tokens=None):
    """Per tree round: root-hit rates (candidate 1, 2, later, any), child hits, extra tokens and rows, drafting ms; the
    fired share of gated solo rounds (the rest skipped: odd/even position, score, path) and the extra tokens' share of
    the output. None when no gated round was seen."""
    if not d:
        return None
    fired = d.get("fired", 0)
    gated = fired + d.get("skipped_parity", 0) + d.get("skipped_other", 0)
    if not gated:
        return None
    r = lambda x: None if x is None else round(x, 4)  # noqa: E731
    per = lambda k: r(d.get(k, 0) / fired) if fired else None  # noqa: E731
    hits = d.get("root_hit_c1", 0) + d.get("root_hit_c2", 0) + d.get("root_hit_later", 0)
    return dict(fired=fired, gated=gated, fired_share=r(fired / gated),
                skipped_parity=d.get("skipped_parity", 0), skipped_other=d.get("skipped_other", 0),
                c1=per("root_hit_c1"), c2=per("root_hit_c2"), later=per("root_hit_later"),
                hit=r(hits / fired) if fired else None, child=per("child_hit"),
                extra_per_fired=per("tokens_committed_extra"), rows_per_fired=per("rows_extra"),
                draft_ms_per_fired=per("draft_ms"),
                extra_share=r(d.get("tokens_committed_extra", 0) / output_tokens) if output_tokens else None)


def tree_gain(p, q, f, step_ms, row_ms, rows=2):
    """Modelled phase gain of tree shape (2) (the note's section 3): a gated step commits 1 + h tokens,
    h = p + (1 - p) q, for (S + rows r) instead of S; the phase gain is 1 / ((1 - f) + f / (1 + g)) - 1 with
    g = (1 + h) S / (S + rows r) - 1 and f the gated share of decode time. Fixed costs are not included."""
    h = p + (1 - p) * q
    g = (1 + h) * step_ms / (step_ms + rows * row_ms) - 1
    return 1 / ((1 - f) + f / (1 + g)) - 1


def probe_rates(d):
    """p, q, gated shares of solo steps and decode time, gated step ms (probe cost removed) and the modelled tree (2)
    phase gain at ROW_MS, from probe counters. None without gated or drafted steps."""
    if not d:
        return None
    gated, top1, top2 = d.get("steps_gated", 0), d.get("gated_top1_hit", 0), d.get("gated_top2_hit", 0)
    steps = gated + d.get("steps_drafted", 0) + d.get("steps_other", 0)
    time = d.get("gated_time_ms", 0) + d.get("drafted_time_ms", 0) + d.get("other_time_ms", 0)
    if not steps:
        return None
    r = lambda x: None if x is None else round(x, 4)  # noqa: E731
    p = top1 / gated if gated else None
    q = top2 / (gated - top1) if gated > top1 else None
    f = (d.get("gated_time_ms", 0) - d.get("probe_ms", 0)) / (time - d.get("probe_ms", 0)) if time > 0 else None
    step_ms = (d.get("gated_time_ms", 0) - d.get("probe_ms", 0)) / gated if gated else None
    out: dict[str, Any] = dict(
        steps=steps, gated=gated, p=r(p), q=r(q), top4=r(d.get("gated_top4_hit", 0) / gated) if gated else None,
        gated_step_share=r(gated / steps), gated_time_share=r(f),
        gated_step_ms=None if step_ms is None else round(step_ms, 3),
        probe_ms_per_gated=round(d.get("probe_ms", 0) / gated, 3) if gated else None,
        committed_prob_mean=r(d.get("committed_prob_sum", 0) / gated) if gated else None,
        drafted_accepted_per_step=r(d.get("drafted_accepted", 0) / d["steps_drafted"]) if d.get("steps_drafted") else None)
    if p is not None and q is not None and f is not None and step_ms:
        gains = {str(ms): tree_gain(p, q, f, step_ms, ms) for ms in ROW_MS}
        out["tree2_gain"] = {k: round(v, 4) for k, v in gains.items()}
        out["go"] = max(gains.values()) >= GO_GAIN
    return out


def request(base, key, messages, max_tokens, model):
    body = {"model": model, "messages": messages, "tools": TOOLS, "stream": True,
            "stream_options": {"include_usage": True}, "temperature": 0, "max_tokens": max_tokens}
    req = Request(base.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                  {"Content-Type": "application/json", **ww_env.auth_headers(key)})
    began = time.time()
    with urlopen(req, timeout=3600) as resp:
        out = read_stream((line, time.time()) for line in resp)
    out["began"], out["end"] = began, time.time()
    if not out["done"] or not out["usage"]:
        raise RuntimeError(f"incomplete stream (done={out['done']}, usage={out['usage']!r})")
    return out


def row(out, prompt_tokens_expected=None):
    u = out["usage"] or {}
    tokens = u.get("completion_tokens", 0)
    reasoning = (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
    source = "usage" if reasoning is not None else None
    if reasoning is None and COUNT_TOKENS is not None:
        reasoning, source = COUNT_TOKENS(out["reasoning"]), "tokenizer"
    span = (out["last"] - out["first"]) if out["first"] and out["last"] else 0.0
    return dict(prompt_tokens=u.get("prompt_tokens"), cached_tokens=(u.get("prompt_tokens_details") or {}).get(
                    "cached_tokens"), output_tokens=tokens, reasoning_tokens=reasoning,
                reasoning_source=source, reasoning_deltas=out["reasoning_deltas"], content_deltas=out["content_deltas"],
                tool_calls=[c["name"] for c in out["calls"]], finish=out["finish"],
                ttft_s=round(out["first"] - out["began"], 4) if out["first"] else None,
                decode_s=round(span, 4), wall_s=round(out["end"] - out["began"], 4),
                decode_tok_s=round((tokens - 1) / span, 2) if span > 0 and tokens > 1 else None)


def run_task(task, args, key, transcript_dir=None, do_request=request):
    """Drive one task's conversation. Returns the task record (without engine-log fields)."""
    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM.format(project=task["project"])}]
    outputs, rows = [], []
    for turn, text in enumerate(task["turns"]):
        messages.append({"role": "user", "content": text})
        runs = 0
        for r in range(args.requests_per_turn):
            out = do_request(args.base, key, messages, args.max_tokens, args.model)
            outputs.append(out)
            rows.append(dict(turn=turn, request=r, **row(out)))
            calls = [dict(id=f"call_{task['id']}_{turn}_{r}_{i}", type="function",
                          function=dict(name=c["name"], arguments=c["arguments"])) for i, c in enumerate(out["calls"])]
            msg: dict[str, Any] = {"role": "assistant", "content": out["content"]}
            if out["reasoning"]:
                msg["reasoning_content"] = out["reasoning"]
            if calls:
                msg["tool_calls"] = calls
            messages.append(msg)
            if not calls or out["finish"] == "length":
                break
            for c, raw in zip(calls, out["calls"]):
                parsed = parse_args(raw["arguments"])
                messages.append({"role": "tool", "tool_call_id": c["id"],
                                 "content": tool_result(task, turn, raw["name"], parsed, runs)})
                command = parsed.get("command") if isinstance(parsed, dict) else None
                runs += raw["name"] == "run" and isinstance(command, str) and bool(TEST_WORDS.search(command))
    if transcript_dir:
        os.makedirs(transcript_dir, exist_ok=True)
        with open(os.path.join(transcript_dir, f"{task['project']}.json"), "w") as f:
            json.dump(dict(task=task["id"], messages=messages), f, ensure_ascii=False, indent=1)
    return task_record(task, rows, outputs)


def task_record(task, rows, outputs) -> dict[str, Any]:
    tokens = sum(r["output_tokens"] for r in rows)
    reasoning = [r["reasoning_tokens"] for r in rows]
    known = all(x is not None for x in reasoning)
    decode_s = sum(r["decode_s"] for r in rows)
    decode_tokens = sum(max(r["output_tokens"] - 1, 0) for r in rows if r["decode_s"] > 0)
    return dict(task=task["id"], project=task["project"], requests=len(rows), turns=len(task["turns"]),
                output_tokens=tokens, reasoning_tokens=sum(reasoning) if known else None,
                thinking_share=round(sum(reasoning) / tokens, 4) if known and tokens else None,
                reasoning_deltas=sum(r["reasoning_deltas"] for r in rows),
                content_deltas=sum(r["content_deltas"] for r in rows),
                tool_calls=sum(len(r["tool_calls"]) for r in rows),
                length_stops=sum(r["finish"] == "length" for r in rows),
                decode_s=round(decode_s, 3), decode_tok_s=round(decode_tokens / decode_s, 2) if decode_s else None,
                wall_s=round(outputs[-1]["end"] - outputs[0]["began"], 3) if outputs else 0.0,
                t0=outputs[0]["began"] if outputs else None, t1=outputs[-1]["end"] if outputs else None,
                last_prompt_tokens=rows[-1]["prompt_tokens"] if rows else None,
                sha256=output_digest(outputs), rows=rows)


# ------------------------------------------------------------------------------------------------- engine log
def log_epoch(stamp):
    s = stamp.rstrip("Z")
    tz = re.search(r"[+-]\d\d:\d\d$", s)
    if tz:
        s = s[:tz.start()]
    if "." in s:
        a, b = s.split(".", 1)
        s = f"{a}.{b[:6]}"
    dt = datetime.fromisoformat(s + (tz.group(0) if tz else "+00:00"))
    return dt.timestamp()


def spec_lines(log):
    """[(epoch or None, source, rounds, proposed, accepted)] from the engine's per-request speculative lines."""
    out = []
    for line in log.splitlines():
        m = SPEC_RE.search(line)
        if not m:
            continue
        ts = TS_RE.match(line)
        try:
            t = log_epoch(ts.group(1)) if ts else None
        except ValueError:
            t = None
        out.append((t, m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))))
    return out


def spec_totals(lines):
    tot = {s: dict(rounds=0, proposed=0, accepted=0, requests=0) for s in ("learned", "lookup")}
    for _, src, rounds, proposed, accepted in lines:
        t = tot[src]
        t["rounds"] += rounds
        t["proposed"] += proposed
        t["accepted"] += accepted
        t["requests"] += 1
    return tot


def per_step(tot):
    """(accepted per drafted step, proposed per drafted step) over learned + lookup rounds; None without rounds."""
    rounds = sum(t["rounds"] for t in tot.values())
    if not rounds:
        return None, None
    return (round(sum(t["accepted"] for t in tot.values()) / rounds, 3),
            round(sum(t["proposed"] for t in tot.values()) / rounds, 3))


def attribute(records, log, slack=2.0):
    """Add spec totals per task record from the log: a line belongs to the task whose window [t0, next t0) holds its
    timestamp (sequential C1 tasks; the line is printed when the request ends). Lines without timestamps are only
    counted in the session totals. Returns the session totals."""
    lines = spec_lines(log)
    tasks = sorted((r for r in records if r.get("t0") is not None), key=lambda r: r["t0"])
    for i, r in enumerate(tasks):
        hi = tasks[i + 1]["t0"] if i + 1 < len(tasks) else r["t1"] + slack
        mine = [x for x in lines if x[0] is not None and r["t0"] <= x[0] < hi]
        r["spec"] = spec_totals(mine)
        r["accepted_per_step"], r["proposed_per_step"] = per_step(r["spec"])
    lo = tasks[0]["t0"] if tasks else 0
    hi = (tasks[-1]["t1"] + slack) if tasks else float("inf")
    return spec_totals([x for x in lines if x[0] is None or lo <= x[0] < hi])


def fetch_log(args, since):
    if args.log_file:
        with open(args.log_file, errors="replace") as f:
            return f.read()
    if args.log_cmd:
        cmd = [part.replace("{since}", f"{max(since - 2, 0):.3f}") for part in shlex.split(args.log_cmd)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        return r.stdout + r.stderr
    return None


# ------------------------------------------------------------------------------------------------------ session
def summary(records, clients, spec=None, wall=None):
    tokens = sum(r["output_tokens"] for r in records)
    decode_s = sum(r["decode_s"] for r in records)
    decode_tokens = sum(max(x["output_tokens"] - 1, 0) for r in records for x in r["rows"] if x["decode_s"] > 0)
    reasoning = [r["reasoning_tokens"] for r in records]
    known = all(x is not None for x in reasoning)
    out = dict(summary=True, version=VERSION, clients=clients, tasks=[r["task"] for r in records],
               requests=sum(r["requests"] for r in records), output_tokens=tokens,
               reasoning_tokens=sum(reasoning) if known else None,
               thinking_share=round(sum(reasoning) / tokens, 4) if known and tokens else None,
               decode_tok_s=round(decode_tokens / decode_s, 2) if decode_s and clients == 1 else None,
               wall_s=round(wall, 3) if wall is not None else None,
               wall_tok_s=round(tokens / wall, 2) if wall else None,
               sha256=hashlib.sha256("".join(r["sha256"] for r in records).encode()).hexdigest(),
               hashes={job_name(r): r["sha256"] for r in records})
    deltas = [r.get("metrics_delta") for r in records]
    if clients == 1 and deltas and all(deltas):
        steps = sum(d.get("batch_steps", 0) for d in deltas)
        out["batch_steps"] = steps
        # batch_steps also counts the (few, prefix-restored) prefill steps of each request: a lower bound
        out["tokens_per_step"] = round(tokens / steps, 3) if steps else None
    if spec is not None:
        out["spec"] = spec
        out["accepted_per_step"], out["proposed_per_step"] = per_step(spec)
    probe = probe_add(r.get("probe") for r in records) if clients == 1 else None
    if probe is not None:
        out["probe"], out["probe_rates"] = probe, probe_rates(probe)
    tree = tree_add(r.get("tree") for r in records) if clients == 1 else None
    if tree is not None:
        out["tree"], out["tree_rates"] = tree, tree_rates(tree, tokens)
    return out


def load_counter(path):
    """Token counter from the checkpoint tokenizer, or None (no file or no `tokenizers` module)."""
    try:
        from tokenizers import Tokenizer  # type: ignore[import-not-found]
        tok = Tokenizer.from_file(str(path))
    except Exception:
        return None
    return lambda text: len(tok.encode(text, add_special_tokens=False).ids) if text else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default=ww_env.base_url())
    ap.add_argument("--model", default=ww_env.model_id())
    ap.add_argument("--tasks", default=",".join(TASK_IDS), help="comma list of task ids (default: all)")
    ap.add_argument("--clients", type=int, default=1, choices=range(1, 7),
                    help="concurrent sessions; more clients than tasks run distinct variants of the tasks")
    ap.add_argument("--max-tokens", type=int, default=1024, help="per request (thinking + answer + tool calls)")
    ap.add_argument("--requests-per-turn", type=int, default=2,
                    help="tool-call round trips per user turn before the next user turn")
    ap.add_argument("--log-cmd", default="", help="command printing the engine log with -t timestamps; {since} = "
                    "session start (epoch s), e.g. 'docker logs -t --since {since} white-whale-bench'")
    ap.add_argument("--log-file", default="", help="engine log file (docker logs -t format) instead of --log-cmd")
    ap.add_argument("--transcripts", default="", help="directory for the full conversations (CPU lookup replay)")
    ap.add_argument("--tokenizer", default=ww_env.model_file("tokenizer.json"),
                    help="unused unless the server omits usage.completion_tokens_details.reasoning_tokens (then the "
                         "reasoning text is tokenized to count thinking tokens)")
    args = ap.parse_args(argv)
    names = [t for t in args.tasks.split(",") if t]
    bad = [t for t in names if t not in TASK_IDS]
    if bad or not names:
        ap.error(f"unknown task(s) {bad}; known: {', '.join(TASK_IDS)}")
    if args.max_tokens < 16 or args.requests_per_turn < 1:
        ap.error("--max-tokens >= 16 and --requests-per-turn >= 1")
    key = ww_env.client_key(args.base)
    global COUNT_TOKENS
    COUNT_TOKENS = load_counter(args.tokenizer)
    chosen = [t for t in TASKS if t["id"] in names]
    jobs = [variant(chosen[i % len(chosen)], i // len(chosen)) for i in range(max(args.clients, len(chosen)))]
    start = time.time()
    records = []
    lock = threading.Lock()

    def one(task):
        m0 = metrics(args.base, key) if args.clients == 1 else None
        rec = run_task(task, args, key, args.transcripts or None)
        if args.clients == 1:
            m1 = metrics(args.base, key)
            rec["metrics_delta"] = metrics_delta(m0, m1)
            probe = probe_delta(m0, m1)
            if probe is not None:
                rec["probe"], rec["probe_rates"] = probe, probe_rates(probe)
            tree = tree_delta(m0, m1)
            if tree is not None:
                rec["tree"], rec["tree_rates"] = tree, tree_rates(tree, rec["output_tokens"])
            d = rec["metrics_delta"] or {}
            rec["tokens_per_step"] = round(rec["output_tokens"] / d["batch_steps"], 3) if d.get("batch_steps") else None
        with lock:
            records.append(rec)
        return rec

    if args.clients == 1:
        for task in jobs:
            one(task)
    else:
        with ThreadPoolExecutor(args.clients) as pool:
            list(pool.map(one, jobs))
    wall = time.time() - start
    order = {(t["id"], t["project"]): i for i, t in enumerate(jobs)}
    records.sort(key=lambda r: order[(r["task"], r["project"])])
    log = fetch_log(args, start)
    spec = attribute(records, log) if log is not None else None
    if spec is not None and args.clients > 1:
        for r in records:  # concurrent sessions: per-task windows overlap, keep the session totals only
            for k in ("spec", "accepted_per_step", "proposed_per_step"):
                r.pop(k, None)
    for r in records:
        print(json.dumps(r), flush=True)
    print(json.dumps(summary(records, args.clients, spec, wall)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
