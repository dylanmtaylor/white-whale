#!/usr/bin/env python3
"""App-building agent fixture: deterministic multi-turn coding-agent sessions (plan with thinking, then write files),
for measuring decode speed on the text an app-building agent actually produces (planning, thinking, code, tool calls),
in the regime of a real session (v2 defaults): ~40k tokens of frozen agent history before the first task, up to 8,192
tokens and 4 tool round trips per user turn, a 0.5 s tool delay (idle tool prefill can start after 200 ms).

Each task is a 3-4 turn conversation against the OpenAI chat route with three function tools (write_file, read_file,
run). The model plans (thinking on) and writes files; the driver answers every tool call with a canned result (file
written, canned install/test output) after --tool-delay, so the transcript grows like a real agent session. A client's
tasks share one frozen history (tools/app_history.py, seeded: --history N tokens, 0 = none), so from its second task on
the history prefix is restored. Greedy (temperature 0) by default, so every task's output hash is an identity gate;
--temperature > 0 is a measurement only (no seed is sent unless --seed-base: then each request carries a fixed seed derived from
--seed-base, the project and the request's turn and index, so two arms send the same seeds request for request). Task sets (--tasks): `default` (five app-building
tasks, warm_bracket's `app` phase) and `planning` (four tasks whose turns ask for architecture, trade-off and design
reasoning before any code, one with a ~1.8k-token module to review): the low-acceptance free-form planning regime;
`planning-tools` (the planning tasks with a first instruction to look at the workspace with the run tool, so every task's
first request ends in a tool call: WW_IDLE_OWN_OUTPUT round 4). History is
replayed with the driver's own tool-call ids (never the server's), so the prompts of a rerun are byte-identical.

Records (JSONL on stdout): one per task, then one summary record (`"summary": true`):
  task, client, wall_s, requests, output_tokens, reasoning_tokens, thinking_share, decode_tok_s, sha256, t0/t1,
  metrics_delta (batch_steps, requests_started, prefix_reused_tokens, idle_tool_prefill_tokens), tokens_per_step,
  spec (learned/lookup rounds, proposed, accepted, from the engine's per-request `speculative source=...` log lines
  when --log-cmd/--log-file is given), accepted_per_step, proposed_per_step, segments and turns_summary (prefill /
  decode / tool share of wall time, thinking share, decode tok/s and tokens per step in the thinking and the visible
  segment), rows (per request: prompt / restored tokens, ttft_s, ttfv_s (first non-thinking token), thinking and
  visible tokens and tok/s, grid position and predicted restore point (src/model.rs `checkpoints()`) and the
  WW_PREFIX_GRID one (`predicted_restore_grid`, src/model.rs `restore_points()`), the engine's `prefix tier=` line and on
  a grid boot its `prefix grid restore=` line (`grid_line`, kinds incl. `turn`) and the `/metrics` `prefix_grid` delta,
  the engine's `prefill tokens=` line (`prefill_line`) and `prefix turn clips=` line (`clips_line`), the request class
  (`class`: first / tool / user) and the previous request's finish (`prev_finish`), the request's `/metrics`
  `requests[]` row (`prepare_ms`, `engine_ttft_ms`, `engine_restored`, `engine_steps`; C1), the request's own
  output sha256, idle prefill tokens after it); with an engine booted with WW_SPEC_PROBE=1 (C1 only) also probe
  (`/metrics` spec_probe deltas) and probe_rates (p, q, gated share of solo steps and decode time, modelled tree (2)
  phase gain at 0.75 / 1.5 ms per row); with WW_TREE_LOWCONF on (C1) also tree (`/metrics` spec_tree deltas) and
  tree_rates (fired share of gated rounds, root/child hit rates, extra tokens per tree round and their share of the
  output). With --clients > 1 the summary adds clients_summary and
  aggregate_tok_s (session tokens / wall). Task records are written as each task ends, then a `log` record
  (log-derived per-task fields; fold_log merges them), then the summary (regime label, log_error, errors).
benchmarks/harness/warm_bracket.py runs it as the `app` phase (these defaults) and `app-short` (SHORT_ARGS: the pre-v2
quick settings) and parses the log itself.

  python3 tools/app_build.py                              # C1, all tasks, production server ($WW_BASE / :8001)
  python3 tools/app_build.py --history 0 --max-tokens 1024 --requests-per-turn 2 --tool-delay 0   # = app-short
  python3 tools/app_build.py --effort low --tasks fastapi-todo,rust-cli,pandas-pipeline
  python3 tools/app_build.py --log-cmd 'docker logs -t --since {since} white-whale-bench'   # + accepted/proposed
  python3 tools/app_build.py --clients 3                  # three concurrent sessions, task order rotated per client
  python3 tools/app_build.py --tasks planning --temperature 1   # the planning set, sampled (no identity gate)
  python3 tools/app_build.py --tasks planning --think-style terse   # terse reasoning instruction (tools/think_styles.py)

At C1 a table goes to stderr (report_lines): per task and overall, accepted / proposed per drafted step in the
thinking and the visible segment, the probe's gated share, p, q and the tree (2) model (parity-free / -limited).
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
import zlib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any
from urllib.request import Request, urlopen

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # tools/ww_env.py, also under python3 -I
import ww_env  # noqa: E402  (WW_BASE / WW_PORT / WW_MODEL_ID / key resolution)
import app_history  # noqa: E402  (--history: the frozen agent history generator)
import think_styles  # noqa: E402  (--think-style: the reasoning-style instruction)

VERSION = 2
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
# The planning set (`--tasks planning`): turns that ask for architecture, trade-off and design reasoning (thinking on)
# before any code, the regime of a live planning session (free-form prose in the reasoning, ~1.1 accepted drafts per
# step live against ~2.6 on the default set's short planning prose). The FastAPI review task carries a ~1.8k-token
# module (FASTAPI_INVENTORY) in its first turn. Same canned tool results as the default set.
FASTAPI_INVENTORY = '''import asyncio
import sqlite3
import time
import uuid
from datetime import datetime, timedelta
from typing import Optional

import httpx
from fastapi import BackgroundTasks, FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="inventory-service")

DB_PATH = "inventory.db"
conn = sqlite3.connect(DB_PATH, check_same_thread=False)
conn.row_factory = sqlite3.Row

_price_cache: dict[str, tuple[float, float]] = {}
_reservations: list[dict] = []
_stats = {"requests": 0, "reservations": 0, "cache_hits": 0}
_supplier_client: Optional[httpx.AsyncClient] = None
CACHE_TTL = 30.0


class ReserveRequest(BaseModel):
    sku: str
    quantity: int
    customer_id: str


class Reservation(BaseModel):
    id: str
    sku: str
    quantity: int
    customer_id: str
    expires_at: datetime


def init_db():
    cur = conn.cursor()
    cur.execute("CREATE TABLE IF NOT EXISTS stock (sku TEXT PRIMARY KEY, available INTEGER NOT NULL)")
    cur.execute(
        "CREATE TABLE IF NOT EXISTS reservations (id TEXT PRIMARY KEY, sku TEXT, quantity INTEGER, "
        "customer_id TEXT, expires_at TEXT)"
    )
    conn.commit()


@app.on_event("startup")
async def startup():
    init_db()
    asyncio.create_task(expire_loop())


async def get_supplier_client() -> httpx.AsyncClient:
    global _supplier_client
    if _supplier_client is None:
        await asyncio.sleep(0)  # let other startup work run
        _supplier_client = httpx.AsyncClient(base_url="https://supplier.example.com", timeout=5.0)
    return _supplier_client


async def fetch_price(sku: str) -> float:
    now = time.time()
    hit = _price_cache.get(sku)
    if hit and now - hit[1] < CACHE_TTL:
        _stats["cache_hits"] = _stats["cache_hits"] + 1
        return hit[0]
    client = await get_supplier_client()
    resp = await client.get(f"/prices/{sku}")
    resp.raise_for_status()
    price = resp.json()["price"]
    _price_cache[sku] = (price, now)
    return price


def available(sku: str) -> int:
    row = conn.execute("SELECT available FROM stock WHERE sku = ?", (sku,)).fetchone()
    if row is None:
        raise HTTPException(404, f"unknown sku {sku}")
    return row["available"]


@app.post("/reserve", response_model=Reservation)
async def reserve(req: ReserveRequest, background: BackgroundTasks):
    _stats["requests"] += 1
    if req.quantity <= 0:
        raise HTTPException(400, "quantity must be positive")
    have = available(req.sku)
    if have < req.quantity:
        raise HTTPException(409, f"only {have} left")
    price = await fetch_price(req.sku)
    conn.execute("UPDATE stock SET available = ? WHERE sku = ?", (have - req.quantity, req.sku))
    res = Reservation(
        id=str(uuid.uuid4()),
        sku=req.sku,
        quantity=req.quantity,
        customer_id=req.customer_id,
        expires_at=datetime.utcnow() + timedelta(minutes=15),
    )
    conn.execute(
        "INSERT INTO reservations VALUES (?, ?, ?, ?, ?)",
        (res.id, res.sku, res.quantity, res.customer_id, res.expires_at.isoformat()),
    )
    conn.commit()
    _reservations.append(res.model_dump())
    _stats["reservations"] += 1
    background.add_task(notify_customer, res.customer_id, res.id, price * res.quantity)
    return res


@app.delete("/reserve/{reservation_id}")
async def cancel(reservation_id: str):
    for r in _reservations:
        if r["id"] == reservation_id:
            have = available(r["sku"])
            conn.execute("UPDATE stock SET available = ? WHERE sku = ?", (have + r["quantity"], r["sku"]))
            conn.execute("DELETE FROM reservations WHERE id = ?", (reservation_id,))
            conn.commit()
            _reservations.remove(r)
            return {"cancelled": reservation_id}
    raise HTTPException(404, "no such reservation")


async def expire_loop():
    while True:
        now = datetime.utcnow()
        for r in _reservations:
            if r["expires_at"] < now:
                have = available(r["sku"])
                conn.execute("UPDATE stock SET available = ? WHERE sku = ?", (have + r["quantity"], r["sku"]))
                conn.execute("DELETE FROM reservations WHERE id = ?", (r["id"],))
                _reservations.remove(r)
        conn.commit()
        await asyncio.sleep(5)


def notify_customer(customer_id: str, reservation_id: str, total: float):
    # synchronous on purpose: the mail gateway has no async client
    import requests

    requests.post(
        "https://mail.example.com/send",
        json={"to": customer_id, "template": "reserved", "reservation": reservation_id, "total": total},
        timeout=10,
    )


@app.post("/restock/{sku}")
async def restock(sku: str, quantity: int):
    have = available(sku)
    await asyncio.sleep(0.01)  # audit hook placeholder
    conn.execute("UPDATE stock SET available = ? WHERE sku = ?", (have + quantity, sku))
    conn.commit()
    return {"sku": sku, "available": have + quantity}


@app.get("/stats")
async def stats():
    return {**_stats, "open_reservations": len(_reservations), "cached_prices": len(_price_cache)}


@app.get("/quote/{sku}")
async def quote(sku: str, quantity: int = 1):
    prices = await asyncio.gather(*[fetch_price(sku) for _ in range(quantity)])
    return {"sku": sku, "unit": prices[0], "total": sum(prices)}


@app.on_event("shutdown")
async def shutdown():
    if _supplier_client is not None:
        await _supplier_client.aclose()
    conn.close()


CUSTOMER_LIMIT = 20


@app.post("/reserve/bulk")
async def reserve_bulk(items: list[ReserveRequest], background: BackgroundTasks):
    results = []
    for item in items:
        held = sum(r["quantity"] for r in _reservations if r["customer_id"] == item.customer_id)
        if held + item.quantity > CUSTOMER_LIMIT:
            results.append({"sku": item.sku, "error": "customer limit"})
            continue
        try:
            res = await reserve(item, background)
            results.append(res.model_dump())
        except HTTPException as e:
            results.append({"sku": item.sku, "error": e.detail})
    return results


@app.post("/admin/import")
async def import_stock(rows: dict[str, int]):
    cur = conn.cursor()
    cur.execute("BEGIN")
    for sku, qty in rows.items():
        cur.execute("INSERT OR REPLACE INTO stock VALUES (?, ?)", (sku, qty))
        await asyncio.sleep(0)  # yield so large imports do not block the loop
    conn.commit()
    _price_cache.clear()
    return {"imported": len(rows)}


@app.get("/reservations/{customer_id}")
async def list_reservations(customer_id: str):
    mine = [r for r in _reservations if r["customer_id"] == customer_id]
    for r in mine:
        r["total"] = await fetch_price(r["sku"]) * r["quantity"]
    return mine
'''
PLANNING_TASKS: list[dict[str, Any]] = [
    dict(id="plan-configurator-state", project="configurator-plan", install="added 238 packages, audited 239 packages in 7s",
         turns=[
             "We are building a Three.js product configurator (Vite, TypeScript) for modular sofas: the customer picks "
             "a layout from up to six modules (corner, armless seat, chaise, ottoman), a fabric per module from 40 "
             "fabrics, leg style and cushion firmness; the scene must update live, prices come from a rules table "
             "with bundle discounts, configurations must be shareable by URL and saved to the customer account, and "
             "undo/redo is required. Before writing any code, design the data model and the state management. Weigh "
             "three options in depth: (a) a single immutable store with reducers and a scene-sync layer that diffs "
             "the state, (b) an observable/signals model where scene objects subscribe to fine-grained fields, (c) an "
             "entity-component approach where the scene graph is the source of truth and the UI reads from it. For "
             "each, reason about undo/redo, URL encoding, validation of invalid layouts, rendering cost of updates, "
             "testability and how a new module type would be added. Pick one and justify it, then scaffold the project "
             "(package.json, tsconfig.json, vite.config.ts, index.html) and write the state types.",
             "Before implementing, think through the failure cases of the design you picked: two modules snapped to "
             "the same anchor, a fabric discontinued after a configuration was shared, a URL from an older schema "
             "version, and undo across a layout change that removed a module. Decide how each is handled and where in "
             "the code that logic lives, then implement src/state.ts and src/pricing.ts with the rules table.",
             "The product team now wants a 'compare two configurations side by side' view and server-side price "
             "validation at checkout. Reason about what this changes in the architecture (shared code between client "
             "and server, the rules table as data, versioning), list the risks, decide, then make the changes.",
         ],
         tests=["vite v6.0.7 building for production...\nsrc/state.ts:88:5 - error TS2322: Type 'ModuleId | undefined' "
                "is not assignable to type 'ModuleId'.\nFound 1 error.",
                "vite v6.0.7 building for production...\n✓ 24 modules transformed.\n✓ built in 2.73s"]),
    dict(id="plan-fastapi-review", project="inventory-service", install="Successfully installed fastapi-0.115.6 "
         "uvicorn-0.34.0 httpx-0.28.1 requests-2.32.3 pytest-8.3.4 pytest-asyncio-0.25.0",
         turns=[
             "Review this FastAPI module (app/main.py of our inventory service) for concurrency bugs. It runs under "
             "uvicorn with 4 workers in production and we see oversold stock, occasional 'database is locked' errors "
             "and the event loop stalling for seconds. Before changing anything, go through it carefully: for every "
             "bug, explain the interleaving or the blocking call that causes it, how likely it is under load, and its "
             "consequence. Then plan the fix: what changes in the storage layer, the in-memory state, the background "
             "work and the HTTP clients, in which order, and how we test each fix (including how to reproduce the "
             "races in a test). Do not write code yet.\n\n```python\n" + FASTAPI_INVENTORY + "```",
             "Good. Now weigh two directions for the storage layer: keep SQLite with a single writer and proper "
             "transactions (BEGIN IMMEDIATE, conditional UPDATE ... WHERE available >= ?), or move to PostgreSQL with "
             "row locks or SERIALIZABLE transactions. Consider the 4-worker deployment, the expiry loop running in "
             "every worker, the in-memory caches, and the migration cost. Decide, then write the new storage module "
             "and the fixed reserve/cancel endpoints with tests that reproduce the oversell race.",
             "Here is the test run:\n\n____ test_concurrent_reserve_never_oversells ____\nE   assert 11 <= 10\n"
             "FAILED tests/test_reserve.py::test_concurrent_reserve_never_oversells\n1 failed, 8 passed in 2.31s\n\n"
             "Reason about why the race is still possible with your change before touching the code, then fix it.",
         ],
         tests=["____ test_concurrent_reserve_never_oversells ____\nE   assert 11 <= 10\n1 failed, 8 passed in 2.31s",
                "============ 10 passed in 2.44s ============"]),
    dict(id="plan-rust-async", project="sync-cli-async", install="    Updating crates.io index\n     Locking 112 packages",
         turns=[
             "We maintain `syncr`, a Rust CLI (clap, ~12k lines) that mirrors files between a local directory and an "
             "S3-compatible bucket. Today it is fully synchronous: blocking reqwest, std::fs, a rayon pool for "
             "hashing, a progress bar with indicatif, and a SQLite state database via rusqlite. Uploads of many small "
             "files are slow and we want to move to tokio with bounded concurrency. Plan the migration before any "
             "code: which crates change (reqwest async, aws-sdk-s3 or keep raw HTTP, tokio::fs or spawn_blocking), "
             "what stays synchronous and why, how rusqlite (not Send across awaits) is handled, how cancellation "
             "(Ctrl-C) and retries with backoff work, how errors are reported, and how to keep the CLI usable during "
             "the migration. List the risks with their likelihood and mitigations, and order the steps so every step "
             "ships and is testable. Then write the new Cargo.toml and the src/runtime.rs skeleton.",
             "Reason about the concurrency limits in detail: per-host connection limits, memory for in-flight file "
             "buffers, the progress bar under concurrency, and backpressure from the state database. Choose the "
             "structure (a JoinSet with a semaphore, a bounded channel pipeline, or buffer_unordered on a stream), "
             "justify it, then implement the upload pipeline.",
             "cargo test says:\n\nerror: future cannot be sent between threads safely\n  --> src/state.rs:41:5\n   "
             "= help: within `rusqlite::Connection`, the trait `Sync` is not implemented for `RefCell<...>`\n\n"
             "Think about the options (a dedicated state thread with a channel, a Mutex around the connection, "
             "spawn_blocking per call), pick one, and fix it.",
         ],
         tests=["error: future cannot be sent between threads safely\n  --> src/state.rs:41:5\nerror: could not "
                "compile `syncr` due to 1 previous error",
                "running 23 tests\n.......................\ntest result: ok. 23 passed; 0 failed; finished in 0.41s"]),
    dict(id="plan-dashboard-spec", project="ops-dashboard", install="added 402 packages in 12s",
         turns=[
             "Write the technical plan for an operations dashboard for our fleet of 300 delivery vans: a live map with "
             "van positions (updates every 5 s), per-van status (route progress, battery or fuel, alerts), a timeline "
             "of incidents, and daily KPIs (on-time rate, distance, energy per km). Users are 20 dispatchers on "
             "desktop. Think it through before any code: the components and their boundaries, the data flow from the "
             "telematics feed (WebSocket vs SSE vs polling, server aggregation, client state), what is computed on "
             "the server versus the client, how the map stays smooth with 300 moving markers, error and stale-data "
             "handling, access control, and the testing strategy (unit, contract tests against the feed, visual "
             "regression for the map, load testing). Compare at least two architectures and pick one. Then start: "
             "write the project layout and the TypeScript types for the feed messages.",
             "Reason about the incident timeline: how incidents are correlated with van positions, how the client "
             "catches up after a reconnect without missing or duplicating events, and how dispatchers acknowledge "
             "incidents concurrently. Decide the protocol and the state model, then implement the client store and "
             "the reconnect logic with tests.",
             "The load test shows the map dropping to 12 fps with 300 vans and the incident list re-rendering on "
             "every position update. Analyse the likely causes in your design before changing anything, plan the fix, "
             "then implement it.",
         ],
         tests=["Error: expected 300 markers to update within 16 ms, took 81 ms\n Test Files  1 failed | 3 passed (4)",
                "✓ Compiled successfully\n Test Files  4 passed (4)\n      Tests  27 passed (27)"]),
]
# The planning-tools set (`--tasks planning-tools`; WW_IDLE_OWN_OUTPUT round 4, plans/turn-ttft-round2.md section 7):
# the planning tasks, their first user turn prefixed with an instruction to look at the workspace with the run tool
# first, so a task's first request ends in a tool call (a short output) and its tool-result continuation is the
# conversation's first re-send. In session P half the planning user turns were a conversation's first re-send (turn 0
# ends in a length stop, no tool round trip), which only proves the conversation; here the proof comes from the short
# tool round trip before the long answer. Own project names (distinct prompts); turns 1-2, canned results unchanged.
TOOLS_FIRST = ("First look at the workspace: call the run tool with `ls -la` and nothing else, and wait for its output "
               "before you plan. ")
PLANNING_TOOLS_TASKS: list[dict[str, Any]] = [
    dict(t, id=f"{t['id']}-tools", project=f"{t['project']}-tools", turns=[TOOLS_FIRST + t["turns"][0], *t["turns"][1:]])
    for t in PLANNING_TASKS]
TASK_IDS = [t["id"] for t in TASKS]  # the default set (warm_bracket's `app` phase)
PLANNING_IDS = [t["id"] for t in PLANNING_TASKS]
PLANNING_TOOLS_IDS = [t["id"] for t in PLANNING_TOOLS_TASKS]
ALL_TASKS = TASKS + PLANNING_TASKS + PLANNING_TOOLS_TASKS
TASK_BY_ID = {t["id"]: t for t in ALL_TASKS}
# --tasks accepts these set names (and task ids, mixed): default = the five app-building tasks, planning = the four
# design-reasoning tasks, planning-tools = the same four, first turn ending in a tool call
TASK_SETS = {"default": TASK_IDS, "planning": PLANNING_IDS, "planning-tools": PLANNING_TOOLS_IDS}
# Thinking-token counter for servers whose usage lacks reasoning_tokens (set by main from --tokenizer, if loadable).
COUNT_TOKENS = None
TEST_WORDS = re.compile(r"\b(test|pytest|vitest|build|tsc|cargo (check|test|build|run)|npm run|python -m)\b")
SPEC_RE = re.compile(r"speculative source=(learned|lookup) rounds=(\d+) proposed=(\d+) accepted=(\d+)")
TS_RE = re.compile(r"^(\d{4}-\d\d-\d\dT[\d:.]+(?:Z|[+-]\d\d:\d\d)?)\s")
METRIC_KEYS = ("batch_steps", "requests_started", "prefix_reused_tokens", "idle_tool_prefill_tokens")
PREFIX_RE = re.compile(r"prefix tier=(ram|disk) tokens=(\d+)")
# Engine prompt grid (src/model.rs `checkpoints()`, src/prefix.rs PREFIX_BLOCK_TOKENS) and idle tool prefill
# (src/model.rs `finished_tool` / `idle_tool_delay`: 200 ms after a finished request, prompt + output <= the cap).
CHUNK = 12288
PREFIX_BLOCK = 64
GRID_CANDIDATES = 8  # src/model.rs GRID_CANDIDATES (WW_PREFIX_GRID=1)
# Kinds: grid, pow2, last_compute, last_prefix, turn (WW_PREFIX_TURN_STEPS), own-output-exact (an end clip,
# WW_IDLE_OWN_OUTPUT) and own-output-kv (a decode-KV snapshot, WW_PREFIX_OWN_OUTPUT_KV).
GRID_RE = re.compile(r"prefix grid restore=(grid|pow2|last_compute|last_prefix|turn|own-output-exact|own-output-kv) "
                     r"tokens=(\d+) prompt=(\d+) rows_saved=(\d+)( idle)?")
# WW_PREFIX_TURN_STEPS (feature/turn-steps): `prefix turn clips=N prompt=P from=X[ idle]` per prompt with clips; and
# the engine's per-request `prefill tokens=N reused=R seconds=S` line (Session::started, after the restore)
CLIPS_RE = re.compile(r"prefix turn clips=(\d+) prompt=(\d+) from=(\d+)( idle)?")
PREFILL_RE = re.compile(r"prefill tokens=(\d+) reused=(\d+) seconds=([\d.]+)")
# Request classes (docs/notes/turn-ttft-sub-grid-2026-12-11.md section 2.1): the first request of a task (its
# history restore), a +tool-result continuation (request > 0 of a turn), a +user turn (turn > 0, request 0)
CLASSES = ("first", "tool", "user")
IDLE_DELAY_S = 0.2
IDLE_CAP_DEFAULT = 32768
IDLE_MIN_OUTPUT = 512
SLEEP = time.sleep  # the tool delay (tests replace it)
EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra")
# app-short (the pre-v2 quick settings, regression guard): no history, 1,024 tokens, 2 requests per turn, no delay
SHORT_ARGS = ["--history", "0", "--max-tokens", "1024", "--requests-per-turn", "2", "--tool-delay", "0"]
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
    """Task id, plus @project for a C6 variant, plus ~style for a --think-style other than none (its greedy hashes
    are a separate reference, never compared with the plain run's)."""
    name = rec["task"] if rec["project"] == TASK_BY_ID[rec["task"]]["project"] else f"{rec['task']}@{rec['project']}"
    return name + think_styles.tag(rec.get("think_style", think_styles.NONE))


def variant(task, v):
    """Variant v > 0 (client v of --clients): a distinct project name, so the sessions share no prompt."""
    return task if not v else dict(task, project=f"{task['project']}-{v + 1}")


def tool_result(task, turn, name, args, runs, short=False):
    """The canned result of one tool call; `runs` counts this turn's build/test commands so far. short=True
    (--tool-results short): "ok" for every call, so the next prompt ends within a few tokens of the turn's own end
    (the WW_PREFIX_GRID same-block idle case: a tool result under 64 tokens)."""
    if short:
        return "ok"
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


def tool_call_error(call) -> str | None:
    """Why one streamed tool call is invalid against TOOLS (unknown tool, arguments not a JSON object, a required
    argument missing or not a string), else None: the tool-call validity gate (lenient-accept bracket plan)."""
    spec = next((t["function"] for t in TOOLS if t["function"]["name"] == call.get("name")), None)
    if spec is None:
        return f"unknown tool {call.get('name')!r}"
    args = parse_args(call.get("arguments"))
    if not isinstance(args, dict):
        return "arguments are not a JSON object"
    for key in spec["parameters"].get("required", []):
        if not isinstance(args.get(key), str):
            return f"argument {key!r} missing or not a string"
    return None


def parse_args(raw):
    try:
        return json.loads(raw) if isinstance(raw, str) else raw
    except ValueError:
        return None


# --------------------------------------------------------------------------------------------- prompt grid
def checkpoints(prompt: int, chunk: int = CHUNK) -> list[int]:
    """The prefix checkpoints the engine stores and restores for a prompt of `prompt` tokens: a Python copy of
    src/model.rs `checkpoints()` (power-of-two multiples of the chunk below the last checkpoint that are 64-token
    aligned and >= 256, then the last full compute chunk `last_compute` if 64-aligned, then the last 64-token block
    `last_prefix`)."""
    if prompt <= 0:
        return []
    last_compute = (prompt - 1) // chunk * chunk
    last_prefix = (prompt - 1) // PREFIX_BLOCK * PREFIX_BLOCK
    last = min(last_compute, last_prefix)
    points, boundary = [], chunk
    while boundary < last:
        if boundary >= 256 and boundary % PREFIX_BLOCK == 0:
            points.append(boundary)
        boundary *= 2
    if last_compute > 0 and last_compute % PREFIX_BLOCK == 0 and (not points or points[-1] != last_compute):
        points.append(last_compute)
    if last_prefix > 0 and (not points or points[-1] != last_prefix):
        points.append(last_prefix)
    return sorted(set(points))


def restore_points(prompt: int, chunk: int = CHUNK, grid: bool = False) -> list[int]:
    """Restore candidates of a new prompt: a Python copy of src/model.rs `restore_points()`. Legacy (grid False) =
    `checkpoints()`; WW_PREFIX_GRID=1 adds the GRID_CANDIDATES chunk multiples right below `last_compute` (>= chunk,
    64-aligned, >= 256). `grid_candidates` drops none of them when WW_FULL_TAIL_ROWS >= the max context (production)."""
    points = checkpoints(prompt, chunk)
    if grid and prompt > 0:
        last_compute = (prompt - 1) // chunk * chunk
        first = max(last_compute - GRID_CANDIDATES * chunk, chunk)
        points = sorted(set(points) | {at for at in range(first, last_compute, chunk)
                                       if at >= 256 and at % PREFIX_BLOCK == 0})
    return points


def idle_grid_points(start: int, last: int, chunk: int = CHUNK) -> list[int]:
    """Store points of a WW_PREFIX_GRID idle tool replay (src/model.rs `idle_grid_checkpoints`): the chunk multiples
    in (start, last] and `last`, the finished turn's last 64-token block (restored by a next prompt ending in the same
    block, as its `last_prefix`); none when `start` is off the grid or not below `last`."""
    if chunk <= 0 or start % chunk or start >= last:
        return []
    points = [at for at in range(start + chunk, last + 1, chunk) if at % PREFIX_BLOCK == 0]
    return points if points and points[-1] == last else points + [last]


def request_class(turn: int, request: int) -> str:
    """`first` (turn 0, request 0), `tool` (request > 0: the previous request's tool results appended) or `user`
    (turn > 0, request 0: a new user message after the previous turn's last output)."""
    return "tool" if request > 0 else "user" if turn > 0 else "first"


def metrics_request(m, prompt, began, slack_ms=3000.0):
    """The `/metrics` `requests[]` row of one request (API.md): the row with this prompt length whose arrival is
    nearest to the client's start (within slack_ms), or None (no sample, WW_METRICS_REQUESTS=0, another server)."""
    rows = [x for x in ((m or {}).get("requests") or []) if isinstance(x, dict) and x.get("prompt_tokens") == prompt
            and isinstance(x.get("started_at"), (int, float))]
    rows = [x for x in rows if abs(x["started_at"] - began * 1000.0) <= slack_ms]
    return min(rows, key=lambda x: abs(x["started_at"] - began * 1000.0)) if rows else None


def engine_fields(out, prompt):
    """prepare_ms (arrival to queued: body, JSON, template, tokenization), engine_ttft_ms (arrival to the first
    committed token), engine_restored (restored_prefix_tokens) and engine_steps from the request's `/metrics`
    `requests[]` row in the sample taken after its stream (C1); {} without one."""
    x = metrics_request(out.get("m1"), prompt, out.get("began") or 0.0)
    if x is None:
        return {}
    out = dict(prepare_ms=x.get("prepare_ms"), engine_ttft_ms=x.get("ttft_ms"),
               engine_restored=x.get("restored_prefix_tokens"), engine_steps=x.get("steps"))
    if "own_output_wait_ms" in x:  # WW_IDLE_OWN_OUTPUT round 3 engines: the wait for a replay step in flight
        out["own_output_wait_ms"] = x["own_output_wait_ms"]
    return out


def restore_kind(pos: int, prompt: int, chunk: int = CHUNK) -> str:
    """Kind of a restore at `pos` (src/model.rs `restore_kind`, the engine's `prefix grid restore=` label): `grid`
    (not one of the prompt's `checkpoints()`), `last_compute`, `last_prefix` or `pow2`; `none` for no restore."""
    if not pos or prompt <= 0:
        return "none"
    if pos not in checkpoints(prompt, chunk):
        return "grid"
    if pos == (prompt - 1) // chunk * chunk:
        return "last_compute"
    if pos == (prompt - 1) // PREFIX_BLOCK * PREFIX_BLOCK:
        return "last_prefix"
    return "pow2"


def pow2_point(prompt: int, chunk: int = CHUNK) -> int:
    """The largest power-of-two checkpoint (chunk x 2^k) of the prompt's list, 0 when there is none."""
    return max((p for p in checkpoints(prompt, chunk) if p % chunk == 0 and (p // chunk) & (p // chunk - 1) == 0),
               default=0)


def predicted_restore(prompt: int, stored: list[tuple[int, int]], chunk: int = CHUNK, grid: bool = False) -> int:
    """Where the engine would restore `prompt`: the largest of its restore candidates (`checkpoints()`, plus the grid
    points with grid=True: `restore_points()`) that an earlier prompt stored. `stored` = [(earlier prompt tokens,
    tokens of it shared with this prompt)]; a point counts when it is in the earlier prompt's `checkpoints()` (a
    prompt stores only there, grid or not) and within the shared part. Ignores idle tool prefill stores, RAM-tier
    eviction and pins."""
    mine = set(restore_points(prompt, chunk, grid))
    best = 0
    for earlier, shared in stored:
        for p in checkpoints(earlier, chunk):
            if p in mine and p <= shared and p > best:
                best = p
    return best


def prefill_steps(cached: int, prompt: int, chunk: int = CHUNK) -> int:
    """Prompt steps of a request from `cached` to `prompt`: the engine splits at every chunk and checkpoint boundary
    (src/model.rs `prefill_rows`). 0 when nothing is left to compute."""
    if prompt <= cached:
        return 0
    cuts = {p for p in checkpoints(prompt, chunk) if cached < p < prompt}
    pos, n = cached, 0
    while pos < prompt:
        nxt = min([pos + chunk, prompt] + [p for p in cuts if p > pos])
        pos, n = nxt, n + 1
    return n


def grid_label(r: dict[str, Any]) -> str:
    """'restored at X of Y prompt tokens (grid g, predicted Z)' for one request row."""
    return (f"restored at {r.get('restored') or 0} of {r.get('prompt_tokens')} prompt tokens "
            f"(grid {r.get('grid')}, pow2 {r.get('pow2_point')}, predicted {r.get('predicted_restore')})")


# ----------------------------------------------------------------------------------------- segment accounting
def _rate(tokens, seconds):
    return round(tokens / seconds, 2) if seconds and seconds > 0 and tokens else None


def segment_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Wall split and thinking/visible split over request rows (a turn, a task or a client):
    wall = request walls + tool delays; prefill = time to the first output token (includes queueing at C>1);
    decode = first to last output token; other = the rest (stream tail after the last token); shares of wall; thinking share of output tokens; decode tok/s per segment;
    output tokens per batch step per segment (C1 only, from /metrics samples at the thinking -> visible boundary;
    accepted per step ~= tokens per step - 1)."""
    wall = sum(r.get("wall_s") or 0 for r in rows) + sum(r.get("tool_s") or 0 for r in rows)
    pre = sum(r.get("ttft_s") or 0 for r in rows)
    dec = sum(r.get("decode_s") or 0 for r in rows)
    tool = sum(r.get("tool_s") or 0 for r in rows)
    out = sum(r.get("output_tokens") or 0 for r in rows)
    think = [r.get("reasoning_tokens") for r in rows]
    known = all(x is not None for x in think)
    tt = sum(x or 0 for x in think) if known else None
    t_s = sum(r.get("thinking_s") or 0 for r in rows)
    v_s = sum(r.get("visible_s") or 0 for r in rows)
    t_tok = sum(r.get("thinking_tokens") or 0 for r in rows if r.get("thinking_s"))
    v_tok = sum(r.get("visible_tokens") or 0 for r in rows if r.get("visible_s"))
    seg: dict[str, Any] = dict(
        requests=len(rows), wall_s=round(wall, 3), prefill_s=round(pre, 3), decode_s=round(dec, 3),
        tool_s=round(tool, 3), other_s=round(wall - pre - dec - tool, 3),
        prefill_share=round(pre / wall, 4) if wall else None, decode_share=round(dec / wall, 4) if wall else None,
        tool_share=round(tool / wall, 4) if wall else None,
        output_tokens=out, thinking_tokens=tt, thinking_share=round(tt / out, 4) if tt is not None and out else None,
        thinking_tok_s=_rate(t_tok, t_s), visible_tok_s=_rate(v_tok, v_s),
        prompt_tokens_max=max((r.get("prompt_tokens") or 0 for r in rows), default=0),
        restored_tokens=sum(r.get("restored") or 0 for r in rows),
        computed_prompt_tokens=sum(max((r.get("prompt_tokens") or 0) - (r.get("restored") or 0), 0) for r in rows))
    for part in ("thinking", "visible"):
        steps = [r.get(f"{part}_steps") for r in rows]
        toks = [r.get(f"{part}_tokens") for r in rows]
        pairs = [(t, s) for t, s in zip(toks, steps) if s and t is not None]
        if pairs:
            tps = sum(t for t, _ in pairs) / sum(s for _, s in pairs)
            seg[f"{part}_tokens_per_step"] = round(tps, 3)
            seg[f"{part}_accepted_per_step"] = round(tps - 1, 3)
        acc = [(r.get(f"{part}_probe") or {}) for r in rows]
        drafted = sum(a.get("steps_drafted", 0) for a in acc)
        if drafted:
            seg[f"{part}_drafted_accepted_per_step"] = round(sum(a.get("drafted_accepted", 0) for a in acc) / drafted, 3)
            seg[f"{part}_drafted_proposed_per_step"] = round(sum(a.get("drafted_proposed", 0) for a in acc) / drafted, 3)
        rates = probe_rates(probe_add(r.get(f"{part}_probe") for r in rows))
        if rates is not None:
            seg[f"{part}_probe_rates"] = rates  # p, q, gated share and the tree model within the segment
    return seg


def turn_summaries(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    turns = sorted({r["turn"] for r in rows})
    return [dict(turn=t, **segment_summary([r for r in rows if r["turn"] == t])) for t in turns]


# ------------------------------------------------------------------------------------------------------- stream
def read_stream(lines, on_visible=None) -> dict[str, Any]:
    """Parse an OpenAI chat-completions SSE stream (iterable of bytes lines, with the arrival time of each).
    Returns reasoning, content, tool calls (name, arguments, server id), usage, finish, delta counts and times
    (`visible_first`: the first content or tool-call delta; `on_visible()` is called once at that moment)."""
    # Typed accumulators; `out` gets the joined values at the end.
    reasoning: list[str] = []
    content: list[str] = []
    calls: dict[int, dict[str, Any]] = {}
    reasoning_deltas = content_deltas = 0
    out: dict[str, Any] = dict(usage=None, finish=None, done=False, first=None, last=None, reasoning_end=None,
                               visible_first=None, visible_mark=None)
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
            if (delta.get("content") or delta.get("tool_calls")) and out["visible_first"] is None:
                out["visible_first"] = t
                if on_visible is not None:
                    out["visible_mark"] = on_visible()
            if thought or delta.get("content") or delta.get("tool_calls"):
                out["first"] = out["first"] or t
                out["last"] = t
    return dict(reasoning="".join(reasoning), content="".join(content), calls=[calls[k] for k in sorted(calls)],
                usage=out["usage"], finish=out["finish"], done=out["done"], first=out["first"], last=out["last"],
                reasoning_deltas=reasoning_deltas, content_deltas=content_deltas, reasoning_end=out["reasoning_end"],
                visible_first=out["visible_first"], visible_mark=out["visible_mark"])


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


def grid_delta(before, after):
    """`/metrics` `prefix_grid` counter deltas (WW_PREFIX_GRID set at boot) between two samples, or None."""
    a, b = (before or {}).get("prefix_grid"), (after or {}).get("prefix_grid")
    if not isinstance(a, dict) or not isinstance(b, dict):
        return None
    return {k: b[k] - a.get(k, 0) for k in b if isinstance(b[k], (int, float)) and not isinstance(b[k], bool)}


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


def tree_gain_parity(p, q, f, step_ms, row_ms, fixed_ms=0.0):
    """The parity-limited tree (2) phase gain (the note's section 3.1: trees fire only at odd anchor positions):
    phi = 1 / (2 - h) of the gated steps carry a tree, g = (1 + phi h) S / (S + phi (2 r + F)) - 1, then the same
    phase formula as tree_gain."""
    h = p + (1 - p) * q
    phi = 1 / (2 - h)
    g = (1 + phi * h) * step_ms / (step_ms + phi * (2 * row_ms + fixed_ms)) - 1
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
        out["tree2_gain_parity"] = {str(ms): round(tree_gain_parity(p, q, f, step_ms, ms), 4) for ms in ROW_MS}
        out["go"] = max(gains.values()) >= GO_GAIN
    return out


def request(base, key, messages, max_tokens, model, extra=None, metrics_fn=None):
    """One streamed chat completion. `extra`: body fields (reasoning_effort, thinking); `metrics_fn`: C1 /metrics
    sampler, called before the request, at the first visible delta and after the stream (segment step accounting)."""
    body = {"model": model, "messages": messages, "tools": TOOLS, "stream": True,
            "stream_options": {"include_usage": True}, "temperature": 0, "max_tokens": max_tokens, **(extra or {})}
    req = Request(base.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                  {"Content-Type": "application/json", **ww_env.auth_headers(key)})
    m0 = metrics_fn() if metrics_fn else None
    began = time.time()
    with urlopen(req, timeout=3600) as resp:
        out = read_stream(((line, time.time()) for line in resp), on_visible=metrics_fn)
    out["began"], out["end"] = began, time.time()
    out["m0"], out["m1"] = m0, (metrics_fn() if metrics_fn else None)
    if not out["done"] or not out["usage"]:
        raise RuntimeError(f"incomplete stream (done={out['done']}, usage={out['usage']!r})")
    return out


def restored_tokens(usage):
    """Prefix tokens the server restored: OpenAI `prompt_tokens_details.cached_tokens`, else DeepSeek's
    `prompt_cache_hit_tokens`, else Anthropic's `cache_read_input_tokens`; None when the usage has none."""
    u = usage or {}
    for v in ((u.get("prompt_tokens_details") or {}).get("cached_tokens"), u.get("prompt_cache_hit_tokens"),
              u.get("cache_read_input_tokens")):
        if isinstance(v, int):
            return v
    return None


def row(out, prompt_tokens_expected=None):
    u = out["usage"] or {}
    tokens = u.get("completion_tokens", 0)
    reasoning = (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
    source = "usage" if reasoning is not None else None
    if reasoning is None and COUNT_TOKENS is not None:
        reasoning, source = COUNT_TOKENS(out["reasoning"]), "tokenizer"
    span = (out["last"] - out["first"]) if out["first"] and out["last"] else 0.0
    prompt = u.get("prompt_tokens")
    restored = restored_tokens(u)
    r: dict[str, Any] = dict(prompt_tokens=prompt, cached_tokens=(u.get("prompt_tokens_details") or {}).get("cached_tokens"),
             restored=restored, output_tokens=tokens, reasoning_tokens=reasoning,
             reasoning_source=source, reasoning_deltas=out["reasoning_deltas"], content_deltas=out["content_deltas"],
             tool_calls=[c["name"] for c in out["calls"]], finish=out["finish"],
             tool_call_errors=[e for e in (tool_call_error(c) for c in out["calls"]) if e],
             ttft_s=round(out["first"] - out["began"], 4) if out["first"] else None,
             decode_s=round(span, 4), wall_s=round(out["end"] - out["began"], 4),
             decode_tok_s=round((tokens - 1) / span, 2) if span > 0 and tokens > 1 else None,
             began=round(out["began"], 4), end=round(out["end"], 4))
    # thinking / visible segments: thinking = first output delta .. last reasoning delta (its tokens include
    # </think>); visible = the rest, timed from the last reasoning delta (or the first delta without thinking)
    vis_first = out.get("visible_first")
    r["ttfv_s"] = round(vis_first - out["began"], 4) if vis_first else None
    if reasoning is not None:
        visible = max(tokens - reasoning, 0)
        t_end = out.get("reasoning_end")
        r["thinking_tokens"], r["visible_tokens"] = reasoning, visible
        r["thinking_s"] = round(t_end - out["first"], 4) if reasoning and t_end and out["first"] else 0.0
        start = t_end if reasoning and t_end else out["first"]
        r["visible_s"] = round(out["last"] - start, 4) if visible and start and out["last"] else 0.0
        r["thinking_tok_s"] = round((reasoning - 1) / r["thinking_s"], 2) if r["thinking_s"] > 0 and reasoning > 1 else None
        n = visible if reasoning else visible - 1
        r["visible_tok_s"] = round(n / r["visible_s"], 2) if r["visible_s"] > 0 and n > 0 else None
    steps = segment_steps(out, r)
    if steps:
        r.update(steps)
    return r


def segment_steps(out, r):
    """C1 batch steps per segment from the /metrics samples around the request (before, at the first visible delta,
    after): prompt steps (`prefill_steps`, from the restored point) are taken out of the first segment. The boundary
    sample lands a few steps late (SSE + one GET), so this is an approximation at the per-request level. A request
    that never leaves its reasoning (no visible delta) is all thinking."""
    m0, mark, m1 = out.get("m0"), out.get("visible_mark"), out.get("m1")
    if not (m0 and m1 and isinstance(m0.get("batch_steps"), int) and isinstance(m1.get("batch_steps"), int)):
        return None
    pre = prefill_steps(r.get("restored") or 0, r.get("prompt_tokens") or 0)
    total = m1["batch_steps"] - m0["batch_steps"]
    res: dict[str, Any] = dict(batch_steps=total, prefill_steps=pre)
    if r.get("thinking_tokens") and mark and isinstance(mark.get("batch_steps"), int):
        res["thinking_steps"] = max(mark["batch_steps"] - m0["batch_steps"] - pre, 0)
        res["visible_steps"] = m1["batch_steps"] - mark["batch_steps"]
        res["thinking_probe"], res["visible_probe"] = probe_delta(m0, mark), probe_delta(mark, m1)
    elif r.get("thinking_tokens") and out.get("visible_first") is None:
        # no visible delta at all (e.g. a length stop inside the reasoning): every step is a thinking step
        res["thinking_steps"], res["visible_steps"] = max(total - pre, 0), 0
        res["thinking_probe"] = probe_delta(m0, m1)
    else:
        res["visible_steps"] = max(total - pre, 0)
        res["visible_probe"] = probe_delta(m0, m1)
    if res.get("thinking_probe") is None:
        res.pop("thinking_probe", None)
    if res.get("visible_probe") is None:
        res.pop("visible_probe", None)
    return res


def request_seed(args, task, turn, r) -> int | None:
    """--seed-base: a fixed per-request seed (base + crc32 of project, turn and request index, mod 2^31), the same in
    every arm and run; None without --seed-base (no seed field: the engine seeds from entropy)."""
    base = getattr(args, "seed_base", None)
    if base is None:
        return None
    return (base + zlib.crc32(f"{task['project']}:{turn}:{r}".encode())) % 2**31


def request_extra(args) -> dict[str, Any]:
    """Body fields from --effort / --thinking / --temperature (API.md, Thinking and effort): thinking.type
    enabled|disabled, reasoning_effort (a name, or an integer budget 1-100) when given, temperature when not 0."""
    extra: dict[str, Any] = {"thinking": {"type": "disabled" if getattr(args, "thinking", "on") == "off" else "enabled"}}
    effort = getattr(args, "effort", None)
    if effort is not None:
        extra["reasoning_effort"] = int(effort) if str(effort).isdigit() else effort
    kwargs = getattr(args, "chat_template_kwargs", None)
    if kwargs:
        extra["chat_template_kwargs"] = json.loads(kwargs)  # e.g. vLLM: {"thinking": true} (its encoder ignores `thinking`)
    temperature = getattr(args, "temperature", 0.0) or 0.0
    if temperature:
        extra["temperature"] = temperature  # overrides the body's 0 (greedy bodies stay byte-identical)
    return extra


def user_tokens(text: str) -> int:
    """Token estimate of one user message (tokenizer when loadable, else the history generator's prose ratio)."""
    if COUNT_TOKENS is not None:
        return COUNT_TOKENS(text) + app_history.MESSAGE_OVERHEAD
    return int(len(text) / app_history.CPT_CONTENT) + app_history.MESSAGE_OVERHEAD


def new_session(history=None, metrics_fn=None) -> dict[str, Any]:
    """Per-client state across its tasks: the frozen history, the prompts stored so far (for predicted_restore),
    the C1 /metrics sampler."""
    return dict(history=history or [], stored=[], metrics_fn=metrics_fn, last=None)


RESEND = ("exact", "drop-reasoning", "space-reasoning")


def resend_arg(v: str) -> str:
    """--resend: one mode, or a comma list of modes (one per client)."""
    modes = v.split(",")
    if not modes or any(m not in RESEND for m in modes):
        raise argparse.ArgumentTypeError(f"--resend: modes from {', '.join(RESEND)}, comma-separated")
    return v


def client_resend(resend: str, client: int) -> str:
    """The re-send mode of client c: the c-th entry of the --resend list, the last one repeating."""
    modes = resend.split(",")
    return modes[min(client, len(modes) - 1)]


def resent_reasoning(reasoning: str, mode: str = "exact") -> dict[str, str]:
    """The reasoning field of a re-sent assistant turn, as a client re-sends it (--resend): `exact` the model's
    reasoning (omitted when empty; Claude Code, omp's anthropic route), `drop-reasoning` none (Codex), `space-reasoning`
    the reasoning, an empty one as " " (omp's deepseek route; session N). The last two make the WW_IDLE_OWN_OUTPUT
    prediction miss (drop) or, on an engine without the round 3 normalisation, miss on empty reasonings (space)."""
    if mode == "drop-reasoning":
        return {}
    if reasoning:
        return {"reasoning_content": reasoning}
    return {"reasoning_content": " "} if mode == "space-reasoning" else {}


def resent_history(history: list[dict[str, Any]], mode: str = "exact") -> list[dict[str, Any]]:
    """The frozen history as a client of re-send mode `mode` sends it: `drop-reasoning` (Codex) never sends a
    reasoning, so the history's assistant turns lose theirs too (WW_IDLE_OWN_OUTPUT round 4: otherwise the history
    would show a re-sent reasoning in a tool-call turn that a Codex-like client never sends, and the engine's prompt
    proof would credit the conversation); `exact` and `space-reasoning` send it unchanged (every reasoning of the
    generated history is non-empty)."""
    if mode != "drop-reasoning":
        return history
    return [{k: v for k, v in m.items() if k != "reasoning_content"} for m in history]


def run_task(task, args, key, transcript_dir=None, do_request=request, session=None):
    """Drive one task's conversation. Returns the task record (without engine-log fields). With a session history the
    system prompt names the shared workspace /work/projects and the first user turn names the task's project."""
    session = session if session is not None else new_session()
    history = session["history"]
    style = getattr(args, "think_style", think_styles.NONE)
    # the style instruction is prepended to the one system message: once per conversation, before the history
    if history:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": think_styles.apply(SYSTEM.format(project="projects"), style)}, *history]
    else:
        messages = [{"role": "system", "content": think_styles.apply(SYSTEM.format(project=task["project"]), style)}]
    # the style is also named explicitly: on an engine whose WW_THINK_STYLE is terse (production), "none" keeps the
    # plain prompts and their reference hashes; "terse" is applied above and not doubled by the engine
    extra = {**request_extra(args), "think_style": style}
    delay = getattr(args, "tool_delay", 0.0) or 0.0
    cap = getattr(args, "idle_cap", IDLE_CAP_DEFAULT)
    outputs, rows = [], []
    shared = 0  # tokens of this task's prompts shared with earlier tasks (system + history), estimated
    for turn, text in enumerate(task["turns"]):
        if turn == 0 and history:
            text = f"Next task, a new project in /work/projects/{task['project']}. {text}"
        messages.append({"role": "user", "content": text})
        runs = 0
        user_delay = getattr(args, "user_delay", 0.0) or 0.0
        if user_delay > 0 and any(m.get("role") == "assistant" for m in messages):
            SLEEP(user_delay)  # closed loop: the user reads the answer and types (not before a session's first turn)
        for r in range(args.requests_per_turn):
            seed = request_seed(args, task, turn, r)
            req_extra = extra if seed is None else {**extra, "seed": seed}
            out = do_request(args.base, key, messages, args.max_tokens, args.model, req_extra, session["metrics_fn"])
            outputs.append(out)
            rw: dict[str, Any] = dict(turn=turn, request=r, **row(out))
            prompt = rw["prompt_tokens"] or 0
            # request class and the previous request's finish reason (a length stop re-renders shorter: note 2.1)
            rw["class"] = request_class(turn, r)
            rw["prev_finish"] = rows[-1]["finish"] if rows else None
            rw.update(engine_fields(out, prompt))
            if not rows and history:
                shared = max(prompt - user_tokens(text), 0)
            stored = [(p, p if t is task else min(p, shared)) for p, t in session["stored"]]
            rw.update(grid=prompt // CHUNK, pow2_point=pow2_point(prompt), last_compute=(prompt - 1) // CHUNK * CHUNK
                      if prompt else 0, predicted_restore=predicted_restore(prompt, stored),
                      predicted_restore_grid=predicted_restore(prompt, stored, grid=True),
                      sha256=output_digest([out]))
            pg = grid_delta(out.get("m0"), out.get("m1"))
            if pg is not None:
                rw["prefix_grid"] = pg
            session["stored"].append((prompt, task))
            last = session["last"]
            if last is not None and out.get("m0") and last[1]:
                # idle tool prefill ran (or not) between the previous request's end and this request's start
                idle = (out["m0"].get("idle_tool_prefill_tokens") or 0) - (last[1].get("idle_tool_prefill_tokens") or 0)
                last[0]["idle_prefill_tokens"] = idle
            rows.append(rw)
            calls = [dict(id=f"call_{task['id']}_{turn}_{r}_{i}", type="function",
                          function=dict(name=c["name"], arguments=c["arguments"])) for i, c in enumerate(out["calls"])]
            msg: dict[str, Any] = {"role": "assistant", "content": out["content"]}
            msg.update(resent_reasoning(out["reasoning"], session.get("resend") or getattr(args, "resend", "exact")))
            if calls:
                msg["tool_calls"] = calls
            messages.append(msg)
            rw["idle_eligible"] = bool(calls) and delay > IDLE_DELAY_S and out["finish"] != "length" \
                and prompt + rw["output_tokens"] <= cap and rw["output_tokens"] >= IDLE_MIN_OUTPUT
            session["last"] = (rw, out.get("m1"))
            if not calls or out["finish"] == "length":
                rw["tool_s"] = 0.0
                break
            t_tool = time.time()
            for c, raw in zip(calls, out["calls"]):
                parsed = parse_args(raw["arguments"])
                if delay > 0:
                    SLEEP(delay)  # the tool "runs": idle tool prefill may start after 200 ms
                messages.append({"role": "tool", "tool_call_id": c["id"],
                                 "content": tool_result(task, turn, raw["name"], parsed, runs,
                                                        getattr(args, "tool_results", "canned") == "short")})
                command = parsed.get("command") if isinstance(parsed, dict) else None
                runs += raw["name"] == "run" and isinstance(command, str) and bool(TEST_WORDS.search(command))
            rw["tool_s"] = round(time.time() - t_tool, 4)
    if transcript_dir:
        os.makedirs(transcript_dir, exist_ok=True)
        with open(os.path.join(transcript_dir, f"{task['project']}.json"), "w") as f:
            json.dump(dict(task=task["id"], messages=messages), f, ensure_ascii=False, indent=1)
    rec = task_record(task, rows, outputs)
    if style != think_styles.NONE:
        rec["think_style"] = style  # plain records keep their exact fields
    return rec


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
                tool_call_errors=sum(len(r.get("tool_call_errors", [])) for r in rows),
                length_stops=sum(r["finish"] == "length" for r in rows),
                decode_s=round(decode_s, 3), decode_tok_s=round(decode_tokens / decode_s, 2) if decode_s else None,
                wall_s=round(outputs[-1]["end"] - outputs[0]["began"], 3) if outputs else 0.0,
                t0=outputs[0]["began"] if outputs else None, t1=outputs[-1]["end"] if outputs else None,
                last_prompt_tokens=rows[-1]["prompt_tokens"] if rows else None,
                sha256=output_digest(outputs), segments=segment_summary(rows), turns_summary=turn_summaries(rows),
                rows=rows)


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


def prefix_lines(log):
    """[(epoch, tier, tokens)] from the engine's `prefix tier=ram|disk tokens=N` restore lines (timestamped only)."""
    out = []
    for line in log.splitlines():
        m = PREFIX_RE.search(line)
        ts = TS_RE.match(line) if m else None
        if m is None or ts is None:
            continue
        try:
            out.append((log_epoch(ts.group(1)), m.group(1), int(m.group(2))))
        except ValueError:
            continue
    return out


def grid_lines(log):
    """[(epoch, kind, tokens, prompt, rows_saved, idle)] from a WW_PREFIX_GRID boot's per-restore
    `prefix grid restore=<kind> tokens=N prompt=P rows_saved=R[ idle]` lines (timestamped only)."""
    out = []
    for line in log.splitlines():
        m = GRID_RE.search(line)
        ts = TS_RE.match(line) if m else None
        if m is None or ts is None:
            continue
        try:
            out.append((log_epoch(ts.group(1)), m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4)),
                        bool(m.group(5))))
        except ValueError:
            continue
    return out


def prefill_lines(log):
    """[(epoch, tokens, reused, seconds)] from the engine's `prefill tokens=N reused=R seconds=S` lines."""
    out = []
    for line in log.splitlines():
        m = PREFILL_RE.search(line)
        ts = TS_RE.match(line) if m else None
        if m is None or ts is None:
            continue
        try:
            out.append((log_epoch(ts.group(1)), int(m.group(1)), int(m.group(2)), float(m.group(3))))
        except ValueError:
            continue
    return out


def clip_lines(log):
    """[(epoch, clips, prompt, from, idle)] from a WW_PREFIX_TURN_STEPS boot's `prefix turn clips=` lines."""
    out = []
    for line in log.splitlines():
        m = CLIPS_RE.search(line)
        ts = TS_RE.match(line) if m else None
        if m is None or ts is None:
            continue
        try:
            out.append((log_epoch(ts.group(1)), int(m.group(1)), int(m.group(2)), int(m.group(3)), bool(m.group(4))))
        except ValueError:
            continue
    return out


def attach_prefix(records, log, slack=0.25):
    """C1: put each restore line on the request whose start .. first output token window holds it (the engine prints
    it when the request is admitted). Rows without one get prefix_line None; on a WW_PREFIX_GRID boot also the
    foreground `prefix grid restore=` line (grid_line; idle-replay lines are never a request's); the engine's
    `prefill tokens=` line with the request's prompt length (prefill_line: restore to the end of prefill) and on a
    WW_PREFIX_TURN_STEPS boot its foreground `prefix turn clips=` line (clips_line)."""
    lines = prefix_lines(log)
    glines = [x for x in grid_lines(log) if not x[5]]
    plines = prefill_lines(log)
    clines = [x for x in clip_lines(log) if not x[4]]
    for rec in records:
        for r in rec.get("rows", []):
            if r.get("began") is None:
                continue
            hi = r["began"] + (r.get("ttft_s") if r.get("ttft_s") is not None else r.get("wall_s") or 0) + slack
            hit = [x for x in lines if r["began"] - slack <= x[0] <= hi]
            r["prefix_line"] = dict(tier=hit[0][1], tokens=hit[0][2]) if hit else None
            g = [x for x in glines if r["began"] - slack <= x[0] <= hi]
            r["grid_line"] = dict(kind=g[0][1], tokens=g[0][2], prompt=g[0][3], rows_saved=g[0][4]) if g else None
            p = [x for x in plines if r["began"] - slack <= x[0] <= hi and x[1] == r.get("prompt_tokens")]
            r["prefill_line"] = dict(tokens=p[0][1], reused=p[0][2], seconds=p[0][3]) if p else None
            c = [x for x in clines if r["began"] - slack <= x[0] <= hi and x[2] == r.get("prompt_tokens")]
            r["clips_line"] = dict(clips=c[0][1], prompt=c[0][2], start=c[0][3]) if c else None


def fetch_log(args, since):
    """(log text, error): (None, None) without --log-file / --log-cmd; (None, message) when the file cannot be read
    or the command exits non-zero (e.g. a wrong container name): its error text is never parsed as a log."""
    if args.log_file:
        try:
            with open(args.log_file, errors="replace") as f:
                return f.read(), None
        except OSError as e:
            return None, f"log file {args.log_file}: {e}"
    if args.log_cmd:
        cmd = [part.replace("{since}", f"{max(since - 2, 0):.3f}") for part in shlex.split(args.log_cmd)]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True)
        except OSError as e:
            return None, f"log command {cmd[0]}: {e}"
        if r.returncode != 0:
            return None, f"log command exited {r.returncode}: {(r.stderr or r.stdout).strip()[:300]}"
        return r.stdout + r.stderr, None
    return None, None


def regime(records) -> dict[str, Any]:
    """Whether this run measured the real-session regime or repeats: a request that restored more than
    `predicted_restore` (which knows only prompts this process sent) got its prefix from an earlier pass or another
    process (a byte-identical rerun, a warm tier); one that restored less lost an entry (eviction)."""
    rows = [x for r in records for x in r.get("rows", []) if x.get("restored") is not None]
    beyond = sum((x["restored"] or 0) > (x.get("predicted_restore") or 0) for x in rows)
    short = sum((x["restored"] or 0) < (x.get("predicted_restore") or 0) for x in rows)
    if beyond:
        label = (f"repeat regime: {beyond} of {len(rows)} requests restored beyond the in-process prediction (prompts "
                 "stored by an earlier pass); prefill share and TTFT are not the real-session regime")
    elif rows:
        label = "first-pass regime: restores within the in-process prediction (real-session prefill and TTFT)"
    else:
        label = "unknown regime: the server reports no restored tokens"
    return dict(label=label, kind="repeat" if beyond else "first-pass" if rows else "unknown",
                requests=len(rows), restored_beyond_prediction=beyond, restored_below_prediction=short)


def fold_log(records):
    """Task records with the `log` record's per-task fields merged back (spec, accepted/proposed per step, prefix
    lines per request), in a copy; the other records unchanged. For readers of the JSONL output."""
    logs = [r for r in records if r.get("log")]
    per = (logs[-1].get("tasks") or {}) if logs else {}
    out = []
    for r in records:
        if "task" in r and "sha256" in r and job_name(r) in per:
            r = dict(r)
            extra = dict(per[job_name(r)])
            lines = extra.pop("prefix_lines", None)
            glines = extra.pop("grid_lines", None)
            more = {k: extra.pop(f"{k}s", None) for k in ("prefill_line", "clips_line")}
            r.update(extra)
            if lines is not None:
                r["rows"] = [dict(x, prefix_line=pl) for x, pl in zip(r["rows"], lines)]
            if glines is not None:
                r["rows"] = [dict(x, grid_line=gl) for x, gl in zip(r["rows"], glines)]
            for k, v in more.items():
                if v is not None:
                    r["rows"] = [dict(x, **{k: y}) for x, y in zip(r["rows"], v)]
        out.append(r)
    return out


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
               hashes={job_name(r): r["sha256"] for r in records},
               tool_calls=sum(r.get("tool_calls", 0) for r in records),
               tool_call_errors=sum(r.get("tool_call_errors", 0) for r in records),
               segments=segment_summary([x for r in records for x in r.get("rows", [])]))
    if clients > 1:
        per = client_summaries(records)
        out["clients_summary"] = per
        # aggregate: all output tokens over the session wall time (prefill and tool delays included; a sum of the
        # per-client stream rates would overstate it whenever the clients do not overlap); per client: stream rates
        out["aggregate_tok_s"] = out["wall_tok_s"]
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


def client_summaries(records):
    """Per client (--clients > 1): its tasks in order, output tokens, wall (first start .. last end), decode tok/s
    (its output tokens over its own decode seconds) and the segment split of its requests."""
    out = []
    for c in sorted({r.get("client", 0) for r in records}):
        mine = [r for r in records if r.get("client", 0) == c]
        tokens = sum(r["output_tokens"] for r in mine)
        dec = sum(x["decode_s"] for r in mine for x in r.get("rows", []))
        dtok = sum(max(x["output_tokens"] - 1, 0) for r in mine for x in r.get("rows", []) if x["decode_s"] > 0)
        t0 = [r["t0"] for r in mine if r.get("t0") is not None]
        t1 = [r["t1"] for r in mine if r.get("t1") is not None]
        out.append(dict(client=c, tasks=[job_name(r) for r in mine], output_tokens=tokens,
                        wall_s=round(max(t1) - min(t0), 3) if t0 and t1 else None,
                        decode_tok_s=round(dtok / dec, 2) if dec else None,
                        segments=segment_summary([x for r in mine for x in r.get("rows", [])])))
    return out


def _f(x, spec=".3f", none="-"):
    return none if x is None else format(x, spec)


def _pct(x, none="-"):
    return none if x is None else f"{100 * x:.2f}%"


def report_lines(records, s) -> list[str]:
    """A readable per-task and overall table (stderr): decode tok/s, tokens per step, thinking share; per segment
    (thinking / visible) accepted / proposed per drafted step from the probe (else tokens per step - 1, the /metrics
    boundary approximation); the engine log's accepted / proposed per drafted round (whole requests); the probe's
    gated share of solo steps / decode time, p, q, top-4 and the tree (2) model (parity-free / parity-limited at
    ROW_MS). The gate-lever model needs a trace boot (benchmarks/harness/analysis/gate_lever_replay.py)."""
    def seg(g, part):
        a, pr = g.get(f"{part}_drafted_accepted_per_step"), g.get(f"{part}_drafted_proposed_per_step")
        if a is not None:
            return f"{a:.2f}/{_f(pr, '.2f')}"
        approx = g.get(f"{part}_accepted_per_step")
        return f"~{approx:.2f}" if approx is not None else "-"

    def tree(pr):
        if not pr or "tree2_gain" not in pr:
            return "-"
        free, par = pr["tree2_gain"], pr.get("tree2_gain_parity") or {}
        return " ".join(f"{100 * free[str(ms)]:+.2f}/{100 * par.get(str(ms), 0):+.2f}%" for ms in ROW_MS)

    head = (f"{'task':26s} {'tok/s':>7s} {'tok/step':>8s} {'think':>6s} {'think acc/prop':>14s} {'vis acc/prop':>12s} "
            f"{'log acc/prop':>12s} {'gated st/time':>15s} {'p':>6s} {'q':>6s} {'top4':>6s}  tree(2) free/parity @"
            + "/".join(str(ms) for ms in ROW_MS) + " ms")
    lines = [f"temperature {s.get('settings', {}).get('temperature', 0)}"
             + ("" if s.get("identity_gate", True) else " (sampled: hashes are not an identity gate)"), head]
    for name, r in [(job_name(r), r) for r in records] + [("all", s)]:
        g, pr = r.get("segments") or {}, r.get("probe_rates") or {}
        log = (f"{r['accepted_per_step']:.2f}/{_f(r.get('proposed_per_step'), '.2f')}"
               if r.get("accepted_per_step") is not None else "-")
        gated = (f"{_pct(pr.get('gated_step_share'))}/{_pct(pr.get('gated_time_share'))}" if pr else "-")
        lines.append(f"{name:26s} {_f(r.get('decode_tok_s'), '.1f'):>7s} {_f(r.get('tokens_per_step')):>8s} "
                     f"{_f(r.get('thinking_share')):>6s} {seg(g, 'thinking'):>14s} {seg(g, 'visible'):>12s} "
                     f"{log:>12s} {gated:>15s} {_f(pr.get('p')):>6s} {_f(pr.get('q')):>6s} {_f(pr.get('top4')):>6s}  "
                     f"{tree(pr)}")
    for part in ("thinking", "visible"):
        pr = (s.get("segments") or {}).get(f"{part}_probe_rates")
        if pr:
            lines.append(f"  {part} segment: gated {_pct(pr.get('gated_step_share'))} of steps / "
                         f"{_pct(pr.get('gated_time_share'))} of time, p {_f(pr.get('p'))} q {_f(pr.get('q'))}, "
                         f"tree(2) {tree(pr)}")
    probe = s.get("probe")
    if probe and probe.get("confidence_hist"):
        lines.append("  gated confidence histogram (0.1 buckets): " + " ".join(map(str, probe["confidence_hist"]))
                     + "; top-1 hits: " + " ".join(map(str, probe.get("confidence_top1_hit") or [])))
    return lines


def load_counter(path):
    """Token counter from the checkpoint tokenizer, or None (no file or no `tokenizers` module)."""
    try:
        from tokenizers import Tokenizer  # type: ignore[import-not-found]
        tok = Tokenizer.from_file(str(path))
    except Exception:
        return None
    return lambda text: len(tok.encode(text, add_special_tokens=False).ids) if text else 0


def effort_arg(value: str):
    if value in EFFORTS or (value.isdigit() and 1 <= int(value) <= 100):
        return value
    raise argparse.ArgumentTypeError(f"effort must be one of {', '.join(EFFORTS)} or an integer 1-100")


def task_names(spec: str) -> list[str]:
    """Task ids from a --tasks value: set names (TASK_SETS) expand in place, duplicates are dropped (first kept);
    unknown names are returned as they are (the caller reports them)."""
    out: list[str] = []
    for part in (x.strip() for x in spec.split(",")):
        for t in TASK_SETS.get(part, [part] if part else []):
            if t not in out:
                out.append(t)
    return out


def client_jobs(chosen, clients):
    """Client c runs every chosen task, its order rotated by c; c > 0 uses project variants (distinct prompts)."""
    return [[variant(chosen[(c + i) % len(chosen)], c) for i in range(len(chosen))] for c in range(clients)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default=ww_env.base_url())
    ap.add_argument("--model", default=ww_env.model_id())
    ap.add_argument("--tasks", default="default",
                    help="comma list of task ids and set names: default (the five app-building tasks), planning (the "
                         "four design-reasoning tasks); default: default")
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="sampling temperature (0 = greedy: every task hash is an identity gate; > 0 is a measurement "
                         "only: no seed is sent unless --seed-base)")
    ap.add_argument("--seed-base", type=int, default=None,
                    help="send a fixed per-request seed (base + crc32(project:turn:request) mod 2^31), the same in "
                         "every arm; default: no seed field")
    ap.add_argument("--clients", type=int, default=1, choices=range(1, 7),
                    help="concurrent sessions: client c runs every task (order rotated by c, project names and "
                         "history seed + c), so the sessions share no prompt beyond the tool definitions")
    ap.add_argument("--solo-client", type=int, default=None, choices=range(0, 6), metavar="K",
                    help="with --clients 1: run client K's workload of a --clients K+1 run alone (its task rotation, "
                         "project variant and history seed), the solo greedy reference for that client's hashes")
    ap.add_argument("--history", type=int, default=40000,
                    help="tokens of frozen agent history (tools/app_history.py, seeded) before each session's tasks; "
                         "0 = none (the pre-v2 fixture)")
    ap.add_argument("--history-seed", type=int, default=app_history.DEFAULT_SEED)
    ap.add_argument("--max-tokens", type=int, default=8192, help="per request (thinking + answer + tool calls)")
    ap.add_argument("--requests-per-turn", type=int, default=4,
                    help="tool-call round trips per user turn before the next user turn")
    ap.add_argument("--effort", type=effort_arg, default=None,
                    help="reasoning_effort: none|minimal|low|medium|high|xhigh|max|ultra or 1-100 (default: not sent, "
                         "the engine's 75)")
    ap.add_argument("--thinking", choices=("on", "off"), default="on", help="thinking.type enabled|disabled")
    ap.add_argument("--chat-template-kwargs", default=None, metavar="JSON",
                    help="send this JSON object as chat_template_kwargs on every request (other servers: vLLM's DeepSeek "
                         "encoder reads thinking and effort from here, not from `thinking`: '{\"thinking\": true, "
                         "\"reasoning_effort\": \"high\"}'); "
                         "default: not sent")
    ap.add_argument("--think-style", choices=tuple(think_styles.STYLES), default=think_styles.NONE,
                    help="reasoning-style instruction prepended to the system prompt (tools/think_styles.py): none = "
                         "the plain fixture; terse = short bullets/headings/code fragments, compact plan. Recorded in "
                         "settings and in the task hash keys (task~terse): a new greedy reference")
    ap.add_argument("--tool-delay", type=float, default=0.5,
                    help="seconds slept before each canned tool result (> 0.2 lets idle tool prefill start); 0 = the "
                         "pre-v2 instant results")
    ap.add_argument("--user-delay", type=float, default=0.0,
                    help="seconds slept before every user turn after a session's first (closed loop: a user reads and "
                         "types; session N used 2.0); 0 = the fixture's immediate next turn")
    ap.add_argument("--resend", type=resend_arg, default="exact",
                    help="how the client re-sends its own assistant turns (resent_reasoning): exact (default), "
                         "drop-reasoning (Codex), space-reasoning (an empty reasoning as \" \", omp's deepseek route); "
                         "a comma list gives client c the c-th mode (the last repeats), e.g. exact,drop-reasoning for "
                         "a mixed --clients 2 run (review r3 M4); --solo-client K takes the K-th")
    ap.add_argument("--tool-results", choices=("canned", "short"), default="canned",
                    help="canned: file written / install / build and test output (default); short: \"ok\" for every "
                         "call (tool results under 64 tokens: the WW_PREFIX_GRID same-block idle case)")
    ap.add_argument("--idle-cap", type=int, default=int(ww_env.get("WW_IDLE_TOOL_PREFILL_MAX_TOKENS")
                                                         or IDLE_CAP_DEFAULT),
                    help="the engine's WW_IDLE_TOOL_PREFILL_MAX_TOKENS (only for the idle_eligible column)")
    ap.add_argument("--require-probe", action="store_true",
                    help="fail (exit 2) unless /metrics has the spec_probe block (WW_SPEC_PROBE=1 on an image with it)")
    ap.add_argument("--log-cmd", default="", help="command printing the engine log with -t timestamps; {since} = "
                    "session start (epoch s), e.g. 'docker logs -t --since {since} white-whale-bench'")
    ap.add_argument("--log-file", default="", help="engine log file (docker logs -t format) instead of --log-cmd")
    ap.add_argument("--transcripts", default="", help="directory for the full conversations (CPU lookup replay)")
    ap.add_argument("--tokenizer", default=ww_env.model_file("tokenizer.json"),
                    help="unused unless the server omits usage.completion_tokens_details.reasoning_tokens (then the "
                         "reasoning text is tokenized to count thinking tokens)")
    args = ap.parse_args(argv)
    names = task_names(args.tasks)
    bad = [t for t in names if t not in TASK_BY_ID]
    if bad or not names:
        ap.error(f"unknown task(s) {bad}; known: {', '.join(TASK_SETS)}, {', '.join(TASK_BY_ID)}")
    if not 0 <= args.temperature <= 2:
        ap.error("--temperature must be 0 to 2")
    if args.max_tokens < 16 or args.requests_per_turn < 1 or args.history < 0 or args.tool_delay < 0:
        ap.error("--max-tokens >= 16, --requests-per-turn >= 1, --history >= 0 and --tool-delay >= 0")
    if not 0 <= args.user_delay <= 60:
        ap.error("--user-delay must be 0 to 60 seconds")
    if args.tool_delay > IDLE_DELAY_S and args.history >= args.idle_cap:
        print(f"note: prompts start above the idle tool prefill cap ({args.history} >= {args.idle_cap} tokens): idle "
              "prefill cannot fire; boot with WW_IDLE_TOOL_PREFILL_MAX_TOKENS=131072 (and pass --idle-cap) to "
              "exercise it", file=sys.stderr)
    key = ww_env.client_key(args.base)
    if args.require_probe:
        if args.clients != 1:
            ap.error("--require-probe: the probe counters are attributed at C1 only")
        m = metrics(args.base, key)
        if not m or not isinstance(m.get("spec_probe"), dict):
            print("engine has no spec_probe counters: boot an image that has the probe with WW_SPEC_PROBE=1 (an "
                  "older image ignores the flag silently)", file=sys.stderr)
            return 2
    global COUNT_TOKENS
    COUNT_TOKENS = load_counter(args.tokenizer)
    chosen = [t for t in ALL_TASKS if t["id"] in names]  # canonical order, whatever the argument order
    if args.solo_client is not None and args.clients != 1:
        ap.error("--solo-client needs --clients 1")
    solo = args.solo_client or 0
    jobs = client_jobs(chosen, max(args.clients, solo + 1))
    start = time.time()
    records: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    lock = threading.Lock()
    c1 = args.clients == 1

    def emit(rec):
        with lock:
            print(json.dumps(rec), flush=True)

    def one(task, client, session):
        m0 = metrics(args.base, key) if c1 else None
        rec = run_task(task, args, key, args.transcripts or None, session=session)
        rec["client"] = client
        if c1:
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
        emit(rec)  # incrementally: a later failure (an HTTP 429, a dropped stream) keeps the finished tasks
        return rec

    def client(c):
        sampler = (lambda: metrics(args.base, key)) if c1 else None
        mode = client_resend(args.resend, c)
        session = new_session(resent_history(app_history.generate(args.history, args.history_seed + c), mode), sampler)
        session["resend"] = mode
        for task in jobs[c]:
            try:
                one(task, c, session)
            except Exception as e:  # noqa: BLE001  (record it, stop this client, keep the others)
                err = dict(error=f"{type(e).__name__}: {e}", client=c, failed_task=task["id"], project=task["project"])
                with lock:
                    errors.append(err)
                emit(err)
                return

    if c1:
        client(solo)
    else:
        with ThreadPoolExecutor(args.clients) as pool:
            list(pool.map(client, range(args.clients)))
    wall = time.time() - start
    order = {(c, t["id"], t["project"]): (c, i) for c, js in enumerate(jobs) for i, t in enumerate(js)}
    records.sort(key=lambda r: order[(r["client"], r["task"], r["project"])])
    log, log_error = fetch_log(args, start)
    if log_error:
        print(f"warning: engine log unavailable ({log_error}): no spec totals, no prefix lines", file=sys.stderr)
    spec = attribute(records, log) if log is not None else None
    if log is not None and c1:
        attach_prefix(records, log)
    if log is not None or log_error:
        per: dict[str, Any] = {}
        for r in records:
            x: dict[str, Any] = {k: r[k] for k in ("spec", "accepted_per_step", "proposed_per_step") if k in r and c1}
            if c1 and log is not None:
                x["prefix_lines"] = [row.get("prefix_line") for row in r["rows"]]
                x["grid_lines"] = [row.get("grid_line") for row in r["rows"]]
                x["prefill_lines"] = [row.get("prefill_line") for row in r["rows"]]
                x["clips_lines"] = [row.get("clips_line") for row in r["rows"]]
            per[job_name(r)] = x
        emit(dict(log=True, error=log_error, tasks=per))
    s = summary(records, args.clients, spec, wall)
    s["settings"] = dict(history=args.history, history_seed=args.history_seed, max_tokens=args.max_tokens,
                         requests_per_turn=args.requests_per_turn, effort=args.effort, thinking=args.thinking,
                         tool_delay=args.tool_delay, idle_cap=args.idle_cap, tool_results=args.tool_results,
                         temperature=args.temperature, tasks=args.tasks, seed_base=args.seed_base,
                         think_style=args.think_style, solo_client=args.solo_client,
                         chat_template_kwargs=args.chat_template_kwargs)
    if args.think_style != think_styles.NONE:
        s["think_style_text"] = think_styles.text(args.think_style)
    # closed-loop settings only when used: plain summaries keep their exact fields
    if args.user_delay:
        s["settings"]["user_delay"] = args.user_delay
    if args.resend != "exact":
        s["settings"]["resend"] = args.resend
    # greedy only: at T > 0 the hashes differ run to run and are not an identity gate
    s["identity_gate"] = args.temperature == 0
    s["regime"] = regime(records)
    s["log_error"] = log_error
    s["errors"] = errors
    print(f"{s['regime']['label']}", file=sys.stderr)
    if c1:
        print("\n".join(report_lines(records, s)), file=sys.stderr)
    emit(s)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
