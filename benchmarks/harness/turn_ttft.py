#!/usr/bin/env python3
"""Turn-TTFT bracket helper (benchmarks/harness/turn_ttft.sh; plan: plans/turn-ttft-bracket.md; design and measured
decomposition: docs/notes/turn-ttft-sub-grid-2026-12-11.md). Python only: no engine, no GPU for `classes` / `select`.

  classes RUN.jsonl... [--log F] [--json OUT]   per-request classes of tools/app_build.py runs (C1 rows): `first`
                                                (turn 0 request 0: the history restore), `tool` (+tool-result
                                                continuation), `user` (+user turn), `repeat` (any other request
                                                restored to its last 64-token block: a byte-identical re-send);
                                                prompt, restored and computed (tail) rows, TTFT, prepare_ms, engine
                                                prefill seconds, restore kind, clips; per-class table and the
                                                engine-prefill fit (seconds vs tail rows, tails >= 1,000 rows)
  select --kind turn --src BOOTDIR --steps g1,g2 --out F
                                                cold-check picks from a turn-step boot: one +tool, one +user, one
                                                crossing request restored at a turn clip, one fallback restore
                                                (`restore=turn` below the previous request's last_prefix), one per task
  select --kind own-exact ...                   the same from a WW_IDLE_OWN_OUTPUT boot: requests restored at an end
                                                clip (`restore=own-output-exact`), one +user and one +tool, then the
                                                most rows saved (plans/turn-ttft-round2.md phase 2, restored = cold)
  chain --src BOOTDIR --step t1a [--client 0] [--min-gap S]
                                                replay one client's recorded request chain against the serving engine:
                                                the exact recorded messages in order (open loop), the recorded seeds,
                                                temperature, max_tokens and think style, waiting the recorded gap
                                                (tool delay) before each request; prints app_build-format records
  resend --src BOOTDIR --step g1 --key K        re-send one recorded request (optionally at --temperature T --seed S;
                                                --prime-prev sends the previous request first with max_tokens 1 so
                                                the pick restores at its clip); --expect-cold: `restored` must be 0
  pair A.jsonl B.jsonl                          paired per-request TTFT difference of two chain re-sends (B - A)
  closed-loop [--tasks h1|h2] [--user-delay 2] [--resend exact|drop-reasoning|space-reasoning] [--temperature T
              --seed-base S] [--dry-run]        session N's closed-loop protocol: tools/app_build.py with a user think
                                                time before every user turn after a session's first and the client's
                                                re-send mode (Codex drops the reasoning; omp's deepseek route sends an
                                                empty one as " "); records on stdout (plans/turn-ttft-round2.md phase 3)
  closed-pair A.jsonl B.jsonl [--max-session-delta S] [--matched]
                                                two closed-loop runs: per-class TTFT of each, per-session ΔS = B - A,
                                                B's own-output waits; with the gate, exit 5 when a session's ΔS > S;
                                                --matched adds round 4's per-request matched criterion (each request
                                                against the same request of A, same prompt length)

A request is keyed `<task>/<turn>.<request>` (prefix_grid.py request_key). The engine `prefill tokens=N reused=R
seconds=S` line (from Session::started, i.e. after the restore) is attached from the run's engine log (a sibling
`<stem>.engine.log[.gz]`, `server.log[.gz]` of the boot directory, or --log) when the rows do not carry it already.

Cold prefill: the engine has no request flag that bypasses the prefix tier. A cold re-send is the FIRST request of a
fresh boot with an empty private tier (lib.sh / warm_bracket.sh PRIME=none empty $OUT/prefix-scratch), exactly as
prefix_grid.sh's K boots; the planning prompts share the ~38k-token history, so each pick needs its own boot.
"""
import argparse
import gzip
import json
import sys
import time
from pathlib import Path
from statistics import mean, median
from types import SimpleNamespace
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "tools"))  # runs under python3 -I
sys.path.insert(0, str(HERE))
import ww_env  # noqa: E402
import app_build  # noqa: E402

CHUNK, BLOCK = app_build.CHUNK, app_build.PREFIX_BLOCK
CLASSES = ("first", "tool", "user", "repeat")
# Restore kinds (the engine's `prefix grid restore=` labels): a turn clip at an assistant start, at an assistant end
# (WW_IDLE_OWN_OUTPUT: exact), and a decode-KV snapshot (WW_PREFIX_OWN_OUTPUT_KV: a new output class).
OWN_EXACT, OWN_KV = "own-output-exact", "own-output-kv"
TURN_KINDS = ("turn", OWN_EXACT)
FIT_MIN_ROWS = 1000      # note 2.2: the linear branch of engine prefill seconds vs tail rows
WIDE_ROWS = 1000         # plan section 6 co-criterion: `tool` recomputed rows median <= 1,000
# Planning C1 greedy reference with the harness pins (flag off), the 1214 pack (session pack-1214, 2026-12-14, boots
# I1 / I2); the 1017 reference was 2bb91304ddcd (bd69ad3e1899 / f2c88bd52bba / 2c10e19dcca4 / 276dd8351570).
GREEDY_REF = "61da3309f2d4"
TASK_REFS = {"plan-configurator-state": "621a01bf3ed2", "plan-fastapi-review": "78ef2a22c41f",
             "plan-rust-async": "b175f0f4a3e7", "plan-dashboard-spec": "9ca4463c51f7"}


# --------------------------------------------------------------------------------------------- inputs
def read_text(path: Path) -> str:
    path = Path(path)
    if not path.exists():
        gz = path.with_name(path.name + ".gz")
        if not gz.exists():
            return ""
        path = gz
    if path.suffix == ".gz":
        with gzip.open(path, "rt", errors="replace") as f:
            return f.read()
    return path.read_text(errors="replace")


def jsonl(path: Path) -> list[dict[str, Any]]:
    out = []
    for line in read_text(path).splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def load_json(path: Path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def find_log(run: Path) -> Path | None:
    """The engine log of a run: <stem>.engine.log[.gz] beside it, else the boot directory's server.log[.gz]."""
    run = Path(run)
    stem = run.name[:-len(".jsonl")] if run.name.endswith(".jsonl") else run.stem
    for p in (run.with_name(f"{stem}.engine.log"), run.with_name("server.log")):
        if p.exists() or p.with_name(p.name + ".gz").exists():
            return p
    return None


def summary_of(records):
    return next((r for r in reversed(records) if r.get("summary")), None)


# ------------------------------------------------------------------------------------------ classifier
def floor_block(n: int) -> int:
    return n // BLOCK * BLOCK


def last_prefix(prompt: int) -> int:
    """The prompt's last stored point (its generation prompt's 64-token block, note section 6: floor64(prompt - 1))."""
    return floor_block(max(prompt - 1, 0))


def request_key(rec, row) -> str:
    return f"{app_build.job_name(rec)}/{row['turn']}.{row['request']}"


def classify(records: list[dict[str, Any]], log: str | None = None, chunk: int = CHUNK,
             source: str = "") -> list[dict[str, Any]]:
    """One flat row per request of an app_build run (task records with the log record folded in). With `log`
    (engine log text) the restore / grid / prefill / clips lines are attached by time when the rows lack them."""
    recs = [r for r in app_build.fold_log(records) if "task" in r and "rows" in r]
    if log:
        missing = [r for r in recs if any("prefill_line" not in x for x in r["rows"])]
        if missing:
            app_build.attach_prefix(missing, log)
    out = []
    for rec in recs:
        prev = None
        for i, r in enumerate(rec["rows"]):
            prompt = r.get("prompt_tokens") or 0
            restored = r.get("restored") or 0
            structural = r.get("class") or app_build.request_class(r["turn"], r["request"])
            tail = max(prompt - restored, 0)
            repeat = restored >= last_prefix(prompt) and prompt > 0
            cls = "repeat" if repeat and structural != "first" else structural
            gl, pl, cl = r.get("grid_line"), r.get("prefill_line"), r.get("clips_line")
            prev_prompt = prev.get("prompt_tokens") if prev else None
            prev_lp = last_prefix(prev_prompt) if prev_prompt else None
            kind = gl["kind"] if gl else app_build.restore_kind(restored, prompt, chunk) if restored else "none"
            ttft = r.get("ttft_s")
            psec = pl["seconds"] if pl else None
            out.append(dict(
                source=source, key=request_key(rec, r), task=app_build.job_name(rec), project=rec.get("project"),
                client=rec.get("client", 0), index=i, turn=r["turn"], request=r["request"], cls=cls,
                structural=structural, repeat=repeat, prompt=prompt, restored=restored, tail=tail, ttft_s=ttft,
                prepare_ms=r.get("prepare_ms"), engine_ttft_ms=r.get("engine_ttft_ms"),
                prefill_s=psec, prefill_rows=(pl["tokens"] - pl["reused"]) if pl else None,
                outside_ms=round(1000 * (ttft - psec), 1) if ttft is not None and psec is not None else None,
                kind=kind, kind_source="log" if gl else "tokens", rows_saved=gl["rows_saved"] if gl else None,
                clips=cl["clips"] if cl else None, prev_prompt=prev_prompt, prev_last_prefix=prev_lp,
                prev_finish=r.get("prev_finish", prev.get("finish") if prev else None),
                crossing=prev_prompt is not None and (prompt - 1) // chunk > (prev_prompt - 1) // chunk,
                fallback=kind == "turn" and prev_lp is not None and restored < prev_lp,
                finish=r.get("finish"), output_tokens=r.get("output_tokens"), sha256=r.get("sha256"),
                source_sha256=r.get("source_sha256"),
                batch_steps=r.get("batch_steps"), prefill_steps=r.get("prefill_steps"),
                began=r.get("began"), end=r.get("end"), tool_s=r.get("tool_s"),
                decode_tok_s=r.get("decode_tok_s"), own_wait_ms=r.get("own_output_wait_ms")))
            prev = r
    return out


def classify_run(path: Path, log_path: Path | None = None, chunk: int = CHUNK) -> list[dict[str, Any]]:
    path = Path(path)
    lp = log_path or find_log(path)
    return classify(jsonl(path), read_text(lp) if lp else None, chunk, source=path.name)


# --------------------------------------------------------------------------------------------- stats
def pct(xs, q):
    """Percentile (q in 0..100) of the non-None values as the note computed it: the sorted value at index
    round(q / 100 * (n - 1)); None when empty."""
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    return xs[round(q / 100 * (len(xs) - 1))]


def _r(x, d=6):
    return None if x is None else round(x, d)


def class_stats(rows, classes=CLASSES) -> dict[str, dict[str, Any]]:
    """Per class (and `all`): n, TTFT mean / median / p90 / sum, tail rows mean / median / p90, restored-at-a-turn-clip
    share (start or end clip), restores at an end clip (own_exact, WW_IDLE_OWN_OUTPUT) and from a decode-KV snapshot
    (own_kv, WW_PREFIX_OWN_OUTPUT_KV), engine prefill seconds mean, prepare_ms mean, outside-prefill ms median."""
    out = {}
    for c in list(classes) + ["all"]:
        rs = [r for r in rows if c == "all" or r["cls"] == c]
        if not rs:
            continue
        t = [r["ttft_s"] for r in rs if r["ttft_s"] is not None]
        tail = [r["tail"] for r in rs]
        pre = [r["prepare_ms"] for r in rs if r.get("prepare_ms") is not None]
        outside = [r["outside_ms"] for r in rs if r.get("outside_ms") is not None]
        psec = [r["prefill_s"] for r in rs if r.get("prefill_s") is not None]
        out[c] = dict(n=len(rs), ttft_mean=_r(mean(t)) if t else None, ttft_median=_r(median(t)) if t else None,
                      ttft_p90=_r(pct(t, 90)), ttft_sum=_r(sum(t), 3), tail_mean=_r(mean(tail), 1),
                      tail_median=median(tail), tail_p90=pct(tail, 90),
                      restored_turn=sum(r["kind"] in TURN_KINDS for r in rs),
                      turn_share=_r(sum(r["kind"] in TURN_KINDS for r in rs) / len(rs), 3),
                      own_exact=sum(r["kind"] == OWN_EXACT for r in rs),
                      own_kv=sum(r["kind"] == OWN_KV for r in rs),
                      kinds={k: sum(r["kind"] == k for r in rs) for k in sorted({r["kind"] for r in rs})},
                      prefill_s_mean=_r(mean(psec)) if psec else None,
                      prepare_ms_mean=_r(mean(pre), 2) if pre else None,
                      outside_ms_median=_r(median(outside), 1) if outside else None)
    return out


def fit(rows, min_rows=FIT_MIN_ROWS) -> dict[str, Any] | None:
    """Least squares of engine prefill seconds on computed rows (the `prefill tokens=` line: tokens - reused) over
    requests with >= min_rows computed rows: intercept s, slope ms/row, rows/s, n (note section 2.2)."""
    pts = [(r["prefill_rows"], r["prefill_s"]) for r in rows
           if r.get("prefill_rows") is not None and r.get("prefill_s") is not None and r["prefill_rows"] >= min_rows]
    if len(pts) < 2:
        return None
    mx, my = mean(x for x, _ in pts), mean(y for _, y in pts)
    sxx = sum((x - mx) ** 2 for x, _ in pts)
    if not sxx:
        return None
    b = sum((x - mx) * (y - my) for x, y in pts) / sxx
    a = my - b * mx
    return dict(n=len(pts), intercept_s=round(a, 4), slope_ms_per_row=round(1000 * b, 5),
                rows_per_s=round(1 / b) if b > 0 else None,
                max_residual_s=round(max(abs(y - a - b * x) for x, y in pts), 4))


def format_classes(rows, title="") -> str:
    st = class_stats(rows)
    f = lambda x, d=3: "–" if x is None else f"{x:.{d}f}" if isinstance(x, float) else str(x)  # noqa: E731
    out = ([f"## {title}", ""] if title else []) + [
        "| Class | n | TTFT mean / median / p90 s | Σ TTFT s | Tail rows mean / median / p90 | Restored at a turn clip |"
        " Engine prefill s mean | prepare_ms mean | Outside prefill ms median | Own-output exact / KV |",
        "|---|---:|---|---:|---|---:|---:|---:|---:|---|"]
    for c, s in st.items():
        out.append(f"| {c} | {s['n']} | {f(s['ttft_mean'])} / {f(s['ttft_median'])} / {f(s['ttft_p90'])} | "
                   f"{f(s['ttft_sum'], 2)} | {f(s['tail_mean'], 0)} / {s['tail_median']} / {s['tail_p90']} | "
                   f"{s['restored_turn']} | {f(s['prefill_s_mean'])} | {f(s['prepare_ms_mean'], 2)} | "
                   f"{f(s['outside_ms_median'], 1)} | {s['own_exact']} / {s['own_kv']} |")
    ft = fit(rows)
    out += ["", f"Engine prefill fit (tail >= {FIT_MIN_ROWS} rows): " + (
        f"{ft['intercept_s']:.3f} s + {ft['slope_ms_per_row']:.4f} ms/row ({ft['rows_per_s']} rows/s, n {ft['n']}, "
        f"max residual {ft['max_residual_s']:.3f} s)" if ft else "–")]
    return "\n".join(out)


# ------------------------------------------------------------------------------------------- selection
PICK_ORDER = ("tool", "user", "crossing", "fallback", "manyclip")
TURN_GAP = 1024  # WW_PREFIX_TURN_MIN_GAP of arm B (the manyclip estimate)


def est_cold_clips(rows, gap: int = TURN_GAP, chunk: int = CHUNK) -> dict[str, int]:
    """Estimated clip steps of a cold prefill of each request (review finding 4): the earlier requests of the same
    task end in their generation prompt's <|Assistant|>, so their last_prefix blocks are assistant starts of this
    prompt; clips = greedy from last_compute (floor((prompt - 1) / chunk) * chunk) with gap, strictly below this
    request's own last_prefix. History assistant messages are not counted (a lower bound; the K log has the exact N)."""
    out: dict[str, int] = {}
    by_task: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_task.setdefault(r["task"], []).append(r)
    for rs in by_task.values():
        rs = sorted(rs, key=lambda r: r["index"])
        for i, r in enumerate(rs):
            if not r["prompt"]:
                continue
            lc = (r["prompt"] - 1) // chunk * chunk
            lp, at, n = last_prefix(r["prompt"]), lc, 0
            for q in rs[:i]:
                b = last_prefix(q["prompt"]) if q["prompt"] else 0
                if lc < b < lp and b - at >= gap and lp - b >= 64:
                    at, n = b, n + 1
            out[r["key"]] = n
    return out


PICK_FIELDS = ("key", "source", "task", "project", "client", "index", "turn", "request", "structural", "prompt",
               "restored", "tail", "kind", "rows_saved", "clips", "prev_last_prefix", "sha256", "batch_steps",
               "output_tokens", "ttft_s")


def select_own_exact(rows, n=3) -> list[dict[str, Any]]:
    """Cold-check picks among requests restored at an end clip (`restore=own-output-exact`, WW_IDLE_OWN_OUTPUT): one
    +user, one +tool, then the most rows saved; a different task for each pick while one is left. The gate: each pick
    re-sent as the first request of a fresh boot (cold) has the same hash."""
    cands = [r for r in rows if r["kind"] == OWN_EXACT and r["kind_source"] == "log" and r.get("sha256")]
    order = lambda r, tasks: (r["task"] in tasks, -(r["rows_saved"] or 0), -r["prompt"], r["key"])  # noqa: E731
    picked, tasks, keys = [], set(), set()
    for cat in ("user", "tool", "any"):
        cs = sorted((r for r in cands if r["key"] not in keys and (cat == "any" or r["structural"] == cat)),
                    key=lambda r: order(r, tasks))
        have = sum(1 for p in picked if p.get("key"))
        for r in cs[:1 if cat != "any" else max(n - have, 0)]:
            picked.append(dict(category=cat, **{k: r[k] for k in PICK_FIELDS}))
            tasks.add(r["task"])
            keys.add(r["key"])
        if not cs and cat != "any":
            picked.append(dict(category=cat, key=None))
    return picked


def select_turn(rows, n_per=1) -> list[dict[str, Any]]:
    """Cold-check picks among requests restored at a turn clip (`restore=turn`, from the grid log line): one +tool,
    one +user, one crossing a chunk multiple, one fallback (restore=turn below the previous request's last_prefix);
    a different task for each pick while one is left, larger rows saved first. Categories without a candidate are
    returned with key None (the plan then takes the fallback from the default set at C2)."""
    cands = [r for r in rows if r["kind"] == "turn" and r["kind_source"] == "log" and r.get("sha256")]
    est = est_cold_clips(rows)
    match = dict(tool=lambda r: r["structural"] == "tool" and not r["crossing"] and not r["fallback"],
                 user=lambda r: r["structural"] == "user" and not r["crossing"] and not r["fallback"],
                 crossing=lambda r: r["crossing"], fallback=lambda r: r["fallback"])
    picked, tasks, keys = [], set(), set()
    for cat in PICK_ORDER:
        if cat == "manyclip":  # any request with an output hash, most estimated cold clips (worst-case cold cost)
            cs = sorted((r for r in rows if r.get("sha256") and r["key"] not in keys and est.get(r["key"], 0) > 0),
                        key=lambda r: (-est[r["key"]], -r["prompt"], r["key"]))
        else:
            cs = sorted((r for r in cands if match[cat](r) and r["key"] not in keys),
                        key=lambda r: (r["task"] in tasks, -(r["rows_saved"] or 0), -r["prompt"], r["key"]))
        for r in cs[:n_per]:
            picked.append(dict(category=cat, **{k: r[k] for k in (
                "key", "source", "task", "project", "client", "index", "turn", "request", "structural", "prompt",
                "restored", "tail", "kind", "rows_saved", "clips", "prev_last_prefix", "sha256", "batch_steps",
                "output_tokens", "ttft_s")}, est_cold_clips=est.get(r["key"])))
            tasks.add(r["task"])
            keys.add(r["key"])
        if not cs:
            picked.append(dict(category=cat, key=None))
    return picked


# ---------------------------------------------------------------------------------------------- chains
def task_start(messages, project):
    if project:
        mark = f"Next task, a new project in /work/projects/{project}."
        for i, m in enumerate(messages):
            if m.get("role") == "user" and isinstance(m.get("content"), str) and m["content"].startswith(mark):
                return i
    return 0


def request_messages(messages, index, project=None):
    """The messages the task's index-th request sent: the transcript up to the task's index-th assistant message
    (history assistant messages before the task's first user turn are not counted; prefix_grid.py's rule)."""
    seen, start = 0, task_start(messages, project)
    for i, m in enumerate(messages):
        if i < start:
            continue
        if m.get("role") == "assistant":
            if seen == index:
                return messages[:i]
            seen += 1
    raise ValueError(f"transcript has {seen} assistant messages, request {index} not found")


def request_body_extra(settings: dict[str, Any], project: str, turn: int, request: int,
                       temperature: float | None = None, seed: int | None = None) -> dict[str, Any]:
    """The body fields app_build.run_task sent for this request: thinking / effort / temperature (request_extra),
    think_style, and the --seed-base seed (request_seed: the same project, turn and index give the same seed).
    temperature / seed override the recorded ones (the seeded T = 1 re-send of a greedy pick)."""
    t = settings.get("temperature", 0.0) if temperature is None else temperature
    args = SimpleNamespace(thinking=settings.get("thinking", "on"), effort=settings.get("effort"), temperature=t,
                           chat_template_kwargs=settings.get("chat_template_kwargs"))
    extra = {**app_build.request_extra(args), "think_style": settings.get("think_style") or "none"}
    s = seed if seed is not None else app_build.request_seed(
        SimpleNamespace(seed_base=settings.get("seed_base")), dict(project=project), turn, request)
    if s is not None:
        extra["seed"] = s
    return extra


def load_run(src: Path, step: str) -> tuple[list[dict[str, Any]], dict[str, Any], Path]:
    """(records, settings, transcripts dir) of one recorded app_build step in a boot directory."""
    recs = jsonl(Path(src) / f"{step}.jsonl")
    if not recs:
        raise FileNotFoundError(f"{src}/{step}.jsonl: no records")
    s = summary_of(recs) or {}
    return recs, s.get("settings") or {}, Path(src) / f"transcripts-{step}"


def chain_items(records, settings, transcripts: Path, client: int | None = 0, max_gap_s: float = 30.0,
                keys: list[str] | None = None, min_gap_s: float = 0.0) -> list[dict[str, Any]]:
    """The request chain of one client's recorded run, in the order it was sent (row start times): per request its
    key, recorded row, the exact messages (transcript up to its assistant message), body extras (seed, temperature,
    thinking, think style), max_tokens and the gap to wait before sending it (the recorded time between the previous
    request's end and its start: the tool delay; 0 for the first; capped at max_gap_s; at least min_gap_s after the
    first, the "replay fits the gap" arm of plans/turn-ttft-round2.md phase 2)."""
    recs = [r for r in app_build.fold_log(records) if "task" in r and "rows" in r
            and (client is None or r.get("client", 0) == client)]
    flat = []
    for rec in recs:
        tr = load_json(Path(transcripts) / f"{rec['project']}.json")
        if not tr:
            raise FileNotFoundError(f"no transcript {transcripts}/{rec['project']}.json")
        for i, r in enumerate(rec["rows"]):
            flat.append((r.get("began") or 0.0, rec, i, r, tr["messages"]))
    flat.sort(key=lambda x: x[0])
    items, prev_end = [], None
    for began, rec, i, r, msgs in flat:
        key = request_key(rec, r)
        gap = 0.0 if prev_end is None or not began else max(min(max(began - prev_end, 0.0), max_gap_s), min_gap_s)
        prev_end = r.get("end") or prev_end
        if keys is not None and key not in keys:
            continue
        items.append(dict(key=key, task=rec["task"], project=rec["project"], client=rec.get("client", 0),
                          think_style=rec.get("think_style"), index=i, turn=r["turn"], request=r["request"],
                          messages=request_messages(msgs, i, rec["project"]),
                          extra=request_body_extra(settings, rec["project"], r["turn"], r["request"]),
                          max_tokens=settings.get("max_tokens", 8192), gap_s=round(gap, 4), source=r))
    return items


def send(item, base, key, model, request_fn=None, sampler=None, max_tokens=None, extra=None):
    """Send one chain item; returns (output, row) with the app_build row plus class, prev_finish and engine fields."""
    request_fn = request_fn or app_build.request
    o = request_fn(base, key, item["messages"], max_tokens or item["max_tokens"], model, extra or item["extra"],
                   sampler)
    r = dict(turn=item["turn"], request=item["request"], **app_build.row(o))
    r["class"] = app_build.request_class(item["turn"], item["request"])
    r.update(app_build.engine_fields(o, r["prompt_tokens"] or 0))
    r["sha256"] = app_build.output_digest([o])
    src = item["source"]
    r.update(source_sha256=src.get("sha256"), source_prompt=src.get("prompt_tokens"),
             source_restored=src.get("restored"), source_ttft_s=src.get("ttft_s"), gap_s=item["gap_s"],
             prompt_match=r["prompt_tokens"] == src.get("prompt_tokens"))
    return o, r


def run_chain(items, base, key, model, request_fn=None, sampler=None, sleep=time.sleep, emit=None):
    """Open loop: every recorded prompt is sent as recorded, whatever the engine answers now (the next prompt is the
    recorded transcript, not this response). Returns app_build-format task records (rows, per-task sha256)."""
    by_task: dict[tuple, dict[str, Any]] = {}
    outs: dict[tuple, list] = {}
    prev_row = {}
    for it in items:
        if it["gap_s"] > 0:
            sleep(it["gap_s"])
        o, r = send(it, base, key, model, request_fn, sampler)
        tk = (it["client"], it["task"], it["project"])
        r["prev_finish"] = prev_row.get(tk, {}).get("finish")
        prev_row[tk] = r
        rec = by_task.setdefault(tk, dict(task=it["task"], project=it["project"], client=it["client"], rows=[],
                                          chain=True))
        if it.get("think_style") and it["think_style"] != "none":
            rec["think_style"] = it["think_style"]
        rec["rows"].append(r)
        outs.setdefault(tk, []).append(o)
        if emit:
            emit(dict(chain_row=True, key=it["key"], ttft_s=r["ttft_s"], restored=r["restored"],
                      prompt=r["prompt_tokens"], same=r["sha256"] == r["source_sha256"]))
    recs = []
    for tk, rec in by_task.items():
        rec["sha256"] = app_build.output_digest(outs[tk])
        rec["requests"] = len(rec["rows"])
        recs.append(rec)
    return recs


def chain_summary(recs, src_settings, source, wall_s) -> dict[str, Any]:
    rows = [r for rec in recs for r in rec["rows"]]
    return dict(summary=True, chain=True, source=source, requests=len(rows), wall_s=round(wall_s, 3),
                sha256=app_build.hashlib.sha256("".join(r["sha256"] for r in recs).encode()).hexdigest(),
                hashes={app_build.job_name(r): r["sha256"] for r in recs},
                same_as_source=sum(r["sha256"] == r["source_sha256"] for r in rows),
                prompt_mismatches=[r.get("turn") for r in rows if not r["prompt_match"]],
                ttft_sum=round(sum(r["ttft_s"] or 0 for r in rows), 3), settings=src_settings)


# ------------------------------------------------------------------------------------------------ pair
def _by_task(rows) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        out.setdefault(r["key"].split("/")[0], []).append(r)
    return out


def pair(a_rows, b_rows) -> dict[str, Any]:
    """Paired per-request TTFT difference b - a over the keys both chains sent with the same prompt length, per
    class and overall (the plan's kill rule uses the mean gain a - b), and per session (task): Σ TTFT of a and the
    summed difference ΔS (the session criterion, docs/notes/turn-ttft-floor-and-own-output-2026-12-11.md section 3)."""
    ia = {r["key"]: r for r in a_rows}
    out, per = [], {}
    for r in b_rows:
        x = ia.get(r["key"])
        if x is None or x["ttft_s"] is None or r["ttft_s"] is None or x["prompt"] != r["prompt"]:
            continue
        d = round(r["ttft_s"] - x["ttft_s"], 4)
        out.append(dict(key=r["key"], cls=r["cls"], a=x["ttft_s"], b=r["ttft_s"], delta=d, tail_a=x["tail"],
                        tail_b=r["tail"]))
        per.setdefault(r["cls"], []).append(d)
    res = dict(n=len(out), mean_delta=_r(mean(d["delta"] for d in out)) if out else None,
               median_delta=_r(median(d["delta"] for d in out)) if out else None,
               per_class={c: dict(n=len(v), mean_delta=_r(mean(v)), median_delta=_r(median(v))) for c, v in per.items()},
               per_session={t: dict(n=len(rs), base_sum=_r(sum(d["a"] for d in rs), 4),
                                    delta_sum=_r(sum(d["delta"] for d in rs), 4))
                            for t, rs in sorted(_by_task(out).items())},
               rows=out)
    res["gain_s"] = -res["mean_delta"] if res["mean_delta"] is not None else None
    return res


# ----------------------------------------------------------------------------------------- closed loop
# Session N's closed-loop protocol (p2/ud.sh + ud_app_build.py), promoted: tools/app_build.py with a user think time
# before every user turn after a session's first (--user-delay) and a client re-send mode (--resend). Plan:
# plans/turn-ttft-round2.md phase 3.
CLOSED_TASKS = {"h1": "plan-configurator-state,plan-fastapi-review", "h2": "plan-rust-async,plan-dashboard-spec",
                # round 4 (plans/turn-ttft-round2.md section 7): the planning-tools halves
                "h1t": "plan-configurator-state-tools,plan-fastapi-review-tools",
                "h2t": "plan-rust-async-tools,plan-dashboard-spec-tools"}
MISMATCH_LIMIT_S = 0.05  # phase 3: a client whose re-sends never match pays at most +0.05 s per session


def closed_loop_argv(a) -> list[str]:
    """tools/app_build.py arguments of one closed-loop run (`closed-loop`)."""
    argv = ["--base", a.base, "--tasks", CLOSED_TASKS.get(a.tasks, a.tasks), "--history", str(a.history),
            "--user-delay", str(a.user_delay), "--resend", a.resend, "--clients", str(a.clients)]
    if a.model:
        argv += ["--model", a.model]
    if a.temperature:
        argv += ["--temperature", str(a.temperature)]
    if a.seed_base is not None:
        argv += ["--seed-base", str(a.seed_base)]
    if a.transcripts:
        argv += ["--transcripts", a.transcripts]
    if a.log_cmd:
        argv += ["--log-cmd", a.log_cmd]
    return argv


def closed_compare(a_rows, b_rows) -> dict[str, Any]:
    """Two closed-loop runs, A (reference arm) and B: per class TTFT mean / median of each arm, per session (task) the
    TTFT sums and ΔS = B - A (sessions are paired, not requests: at temperature 1 the prompts differ), the largest ΔS
    (`max_session_delta`, the mismatching-client gate), and B's own-output waits (`requests[].own_output_wait_ms`:
    count, sum, max, per session)."""
    def per_class(rows):
        out = {}
        for c in ("tool", "user", "all"):
            t = [r["ttft_s"] for r in rows if (c == "all" or r["cls"] == c) and r["ttft_s"] is not None]
            if t:
                out[c] = dict(n=len(t), mean=_r(mean(t)), median=_r(median(t)))
        return out
    sa, sb = _by_task(a_rows), _by_task(b_rows)
    sessions = {}
    for task in sorted(set(sa) & set(sb)):
        ta = sum(r["ttft_s"] or 0 for r in sa[task])
        tb = sum(r["ttft_s"] or 0 for r in sb[task])
        waits = [r["own_wait_ms"] for r in sb[task] if r.get("own_wait_ms") is not None]
        sessions[task] = dict(n_a=len(sa[task]), n_b=len(sb[task]), ttft_sum_a=_r(ta, 4), ttft_sum_b=_r(tb, 4),
                              delta_s=_r(tb - ta, 4), wait_ms_sum_b=_r(sum(waits), 1))
    waits = [r["own_wait_ms"] for r in b_rows if r.get("own_wait_ms") is not None]
    deltas = [s["delta_s"] for s in sessions.values()]
    # A session missing from an arm, with another request count or a request without a TTFT (an error counts 0 in
    # the sums above) cannot pass the gate: its ΔS would understate the cost.
    incomplete = sorted(t for t in set(sa) | set(sb) if t not in sa or t not in sb or len(sa[t]) != len(sb[t])
                        or any(r["ttft_s"] is None for r in sa[t] + sb[t]))
    return dict(a=per_class(a_rows), b=per_class(b_rows), sessions=sessions, incomplete=incomplete,
                max_session_delta=max(deltas) if deltas else None,
                mean_session_delta=_r(mean(deltas), 4) if deltas else None,
                waits_b=dict(n=len(waits), sum_ms=_r(sum(waits), 1), max_ms=max(waits) if waits else None))


USER_FLOOR_S = 0.30  # plan section 7 speed gate: the matched user-turn median on B at most this


def matched_compare(a_rows, b_rows, noise: float = 0.08, floor: float = USER_FLOOR_S) -> dict[str, Any]:
    """Round 4's per-request matched criterion (plans/turn-ttft-round2.md section 7): each request of B against the same
    request of A (key `<task>/<turn>.<request>`, same prompt length: the conversation is the same up to this request;
    `pair`), so text divergence (a length stop on one arm, tool calls on the other) drops a request instead of moving a
    median. Per class: n matched, median TTFT of A and B on the matched requests, median of the paired deltas; per
    session the matched ΔS; `unmatched` = B's requests without a twin. `gate`: the matched user-turn median delta < 0,
    the matched user-turn median of B at most `floor` (plan section 7: 0.30 s) and no session's matched ΔS above `noise`
    times its A sum (± 8 % noise band)."""
    p = pair(a_rows, b_rows)
    out: dict[str, Any] = dict(n=p["n"], unmatched=len(b_rows) - p["n"], per_class={}, per_session=p["per_session"])
    for c in ("tool", "user", "all"):
        rows = [r for r in p["rows"] if c == "all" or r["cls"] == c]
        if rows:
            out["per_class"][c] = dict(n=len(rows), median_a=_r(median(r["a"] for r in rows)),
                                       median_b=_r(median(r["b"] for r in rows)),
                                       median_delta=_r(median(r["delta"] for r in rows)))
    user = out["per_class"].get("user")
    worst = [t for t, s in p["per_session"].items() if s["delta_sum"] > noise * s["base_sum"]]
    out["sessions_over_noise"] = worst
    gain = bool(user) and user["median_delta"] < 0
    under = bool(user) and user["median_b"] <= floor
    out["gate"] = dict(user_gain=gain, user_floor=under, floor_s=floor, sessions_ok=not worst,
                       passed=gain and under and not worst)
    return out


def cmd_closed_loop(a) -> int:
    argv = closed_loop_argv(a)
    if a.dry_run:
        print(" ".join(["tools/app_build.py", *argv]))
        return 0
    return app_build.main(argv)


def cmd_closed_pair(a) -> int:
    rows_a, rows_b = chain_rows(Path(a.a)), chain_rows(Path(a.b))
    res = closed_compare(rows_a, rows_b)
    if a.matched:
        res["matched"] = matched_compare(rows_a, rows_b)
    if a.max_session_delta is not None:
        worst = res["max_session_delta"]
        res["gate"] = dict(max_session_delta=a.max_session_delta,
                           passed=worst is not None and worst <= a.max_session_delta and not res["incomplete"])
    print(json.dumps(res))
    return 5 if a.max_session_delta is not None and not res["gate"]["passed"] else 0


# -------------------------------------------------------------------------------------------------- main
def _sampler(base, key):
    return lambda: app_build.metrics(base, key)


def cmd_classes(a) -> int:
    rows = []
    for p in a.runs:
        rows += classify_run(Path(p), Path(a.log) if a.log else None, a.chunk)
    print(format_classes(rows, ", ".join(Path(p).name for p in a.runs)))
    if a.json:
        Path(a.json).write_text(json.dumps(dict(rows=rows, classes=class_stats(rows), fit=fit(rows)), indent=1))
    return 0


def cmd_select(a) -> int:
    rows = []
    for step in a.steps.split(","):
        p = Path(a.src) / f"{step}.jsonl"
        if p.exists():
            rows += [dict(r, step=step) for r in classify_run(p, chunk=a.chunk)]
    picks = select_own_exact(rows) if a.kind == "own-exact" else select_turn(rows)
    for p in picks:
        if p.get("key"):
            p["step"] = p["source"][:-len(".jsonl")]
    doc = dict(kind=a.kind, src=str(a.src), steps=a.steps, requests=[p for p in picks if p.get("key")],
               missing=[p["category"] for p in picks if not p.get("key")], rows=len(rows))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(doc, indent=1))
    print(f"select --kind {a.kind}: {len(doc['requests'])} pick(s): "
          + ", ".join(f"{p['category']} {p['key']}" for p in doc["requests"])
          + (f"; none for {', '.join(doc['missing'])}" if doc["missing"] else ""))
    return 0 if doc["requests"] else 3


def cmd_chain(a) -> int:
    recs, settings, tdir = load_run(Path(a.src), a.step)
    keys = a.keys.split(",") if a.keys else None
    items = chain_items(recs, settings, tdir, a.client, a.max_gap, keys, a.min_gap)
    if a.dry_run:
        for it in items:
            print(json.dumps(dict(key=it["key"], gap_s=it["gap_s"], messages=len(it["messages"]),
                                  max_tokens=it["max_tokens"], extra=it["extra"])))
        return 0
    key = ww_env.client_key(a.base)
    model = a.model or ww_env.model_id()
    t0 = time.time()
    out = run_chain(items, a.base, key, model, sampler=_sampler(a.base, key),
                    emit=lambda x: print(json.dumps(x), file=sys.stderr, flush=True))
    for rec in out:
        print(json.dumps(rec), flush=True)
    if a.log_cmd:
        log, err = app_build.fetch_log(SimpleNamespace(log_file=None, log_cmd=a.log_cmd), t0)
        if log is not None:
            app_build.attach_prefix(out, log)
            per = {app_build.job_name(r): dict(prefix_lines=[x.get("prefix_line") for x in r["rows"]],
                                               grid_lines=[x.get("grid_line") for x in r["rows"]],
                                               prefill_lines=[x.get("prefill_line") for x in r["rows"]],
                                               clips_lines=[x.get("clips_line") for x in r["rows"]]) for r in out}
            print(json.dumps(dict(log=True, error=None, tasks=per)), flush=True)
        else:
            print(json.dumps(dict(log=True, error=err, tasks={})), flush=True)
    s = chain_summary(out, settings, f"{a.src}/{a.step}", time.time() - t0)
    print(json.dumps(s), flush=True)
    print(f"chain {a.step}: {s['requests']} requests, {s['same_as_source']} same output as the source, "
          f"Σ TTFT {s['ttft_sum']} s, prompt mismatches {len(s['prompt_mismatches'])}", file=sys.stderr)
    return 1 if s["prompt_mismatches"] else 0


def cmd_resend(a) -> int:
    recs, settings, tdir = load_run(Path(a.src), a.step)
    allitems = chain_items(recs, settings, tdir, None, 0.0)
    idx = next((i for i, it in enumerate(allitems) if it["key"] == a.key), None)
    if idx is None:
        print(f"resend: {a.key} not in {a.src}/{a.step}", file=sys.stderr)
        return 2
    it = allitems[idx]
    key = ww_env.client_key(a.base)
    model = a.model or ww_env.model_id()
    rec: dict[str, Any] = dict(key=a.key, src=f"{a.src}/{a.step}", label=a.label)
    t0 = time.time()
    if a.prime_prev:
        prev = next((x for x in reversed(allitems[:idx]) if x["task"] == it["task"]), None)
        if prev is None:
            print("resend: --prime-prev on a task's first request", file=sys.stderr)
            return 2
        _, pr = send(prev, a.base, key, model, max_tokens=1)
        rec["prime_prev"] = dict(key=prev["key"], prompt=pr["prompt_tokens"], restored=pr["restored"])
    extra = it["extra"]
    if a.temperature is not None or a.seed is not None:
        extra = request_body_extra(settings, it["project"], it["turn"], it["request"], a.temperature, a.seed)
    sampler = _sampler(a.base, key)
    m0 = sampler()
    o, r = send(it, a.base, key, model, sampler=sampler, extra=extra)
    m1 = sampler()
    d = app_build.metrics_delta(m0, m1) or {}
    rec.update(sha256=r["sha256"], source_sha256=it["source"].get("sha256"), restored=r["restored"] or 0,
               prompt=r["prompt_tokens"], prompt_expected=it["source"].get("prompt_tokens"), ttft_s=r["ttft_s"],
               prepare_ms=r.get("prepare_ms"), output_tokens=r["output_tokens"], finish=r["finish"],
               batch_steps=d.get("batch_steps"), source_batch_steps=it["source"].get("batch_steps"),
               tokens_per_step=round(r["output_tokens"] / d["batch_steps"], 3) if d.get("batch_steps") else None,
               temperature=extra.get("temperature", 0), seed=extra.get("seed"),
               prefix_grid=app_build.grid_delta(m0, m1))
    if a.log_cmd:
        log, _ = app_build.fetch_log(SimpleNamespace(log_file=None, log_cmd=a.log_cmd), t0)
        if log:
            tmp = [dict(rows=[dict(r)])]
            app_build.attach_prefix(tmp, log)
            x = tmp[0]["rows"][0]
            rec.update(grid_line=x.get("grid_line"), prefill_line=x.get("prefill_line"), clips_line=x.get("clips_line"))
    ok_cold = rec["restored"] == 0
    rec["status"] = ("prompt mismatch" if rec["prompt"] != rec["prompt_expected"] else
                     "not cold" if a.expect_cold and not ok_cold else
                     "same" if rec["sha256"] == rec["source_sha256"] else "diff")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rec, indent=1))
    print(f"resend {a.label or ''} {a.key}: restored={rec['restored']} ttft={rec['ttft_s']} status={rec['status']}")
    return 0 if rec["status"] in ("same", "diff") else 4


def chain_rows(path: Path) -> list[dict[str, Any]]:
    return classify_run(Path(path))


def cmd_pair(a) -> int:
    p = pair(chain_rows(Path(a.a)), chain_rows(Path(a.b)))
    print(json.dumps({k: v for k, v in p.items() if k != "rows"}))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("classes")
    p.add_argument("runs", nargs="+")
    p.add_argument("--log", default="")
    p.add_argument("--json", default="")
    p.add_argument("--chunk", type=int, default=CHUNK)
    p = sub.add_parser("select")
    p.add_argument("--kind", choices=["turn", "own-exact"], default="turn")
    p.add_argument("--src", required=True)
    p.add_argument("--steps", default="g1,g2")
    p.add_argument("--out", required=True)
    p.add_argument("--chunk", type=int, default=CHUNK)
    for name in ("chain", "resend"):
        p = sub.add_parser(name)
        p.add_argument("--src", required=True)
        p.add_argument("--step", required=True)
        p.add_argument("--base", default=ww_env.base_url())
        p.add_argument("--model", default="")
        p.add_argument("--log-cmd", default="")
        if name == "chain":
            p.add_argument("--client", type=int, default=0)
            p.add_argument("--keys", default="")
            p.add_argument("--max-gap", type=float, default=30.0)
            p.add_argument("--min-gap", type=float, default=0.0, help="wait at least this long before every request "
                           "but the first (a user slower than the recorded fixture)")
            p.add_argument("--dry-run", action="store_true")
        else:
            p.add_argument("--key", required=True)
            p.add_argument("--out", default="")
            p.add_argument("--label", default="")
            p.add_argument("--temperature", type=float, default=None)
            p.add_argument("--seed", type=int, default=None)
            p.add_argument("--prime-prev", action="store_true")
            p.add_argument("--expect-cold", action="store_true")
    p = sub.add_parser("pair")
    p.add_argument("a")
    p.add_argument("b")
    p = sub.add_parser("closed-loop")
    p.add_argument("--base", default=ww_env.base_url())
    p.add_argument("--model", default="")
    p.add_argument("--tasks", default="h1", help="h1, h2 (the planning halves), h1t, h2t (the planning-tools halves) "
                   "or an app_build task list")
    p.add_argument("--history", type=int, default=40000)
    p.add_argument("--user-delay", type=float, default=2.0)
    p.add_argument("--resend", choices=app_build.RESEND, default="exact")
    p.add_argument("--clients", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--seed-base", type=int, default=None)
    p.add_argument("--transcripts", default="")
    p.add_argument("--log-cmd", default="")
    p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("closed-pair")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--max-session-delta", type=float, default=None,
                   help=f"gate: every session's ΔS <= this many seconds (mismatching-client arm: {MISMATCH_LIMIT_S})")
    p.add_argument("--matched", action="store_true",
                   help="add round 4's per-request matched comparison (matched_compare: each request against the same "
                        "request of A; reported, the exit code stays the --max-session-delta gate's)")
    a = ap.parse_args(argv)
    return dict(classes=cmd_classes, select=cmd_select, chain=cmd_chain, resend=cmd_resend, pair=cmd_pair,
                **{"closed-loop": cmd_closed_loop, "closed-pair": cmd_closed_pair})[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
