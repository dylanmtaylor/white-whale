#!/usr/bin/env python3
"""Prefix-grid bracket helper (benchmarks/harness/prefix_grid.sh; plan: plans/prefix-grid-bracket.md).

The shell driver boots the arms (L1 G1 G2 L2 [I1] [S0 S1], cold-identity boots K<n>, the c1+25k guard) and leaves one
directory per boot under the session directory; this helper selects the cold-check requests, sends them, and turns the
directories into the report. Subcommands:

  scan   LOG                          number of fatal engine-log lines (warm_bracket.FATAL); .gz accepted
  select --out D [--n 3]              pick the cold-check requests from G1 (fallback G2): requests whose predicted grid
                                      restore lies beyond the predicted legacy one -> D/select.json
  cold   --out D --index i --arm K    re-send selected request i verbatim (G1's transcript) to the serving engine as its
                                      first request -> D/<K>/cold.json (sha256, restored tokens, TTFT)
  report --out D                      D/report.md + D/summary.json; prints the verdict line
  select --kind turn --out D [--src DIR] [--steps g1,g2]
                                      turn-TTFT bracket picks (turn_ttft.py select): requests restored at a turn clip
                                      (+tool, +user, crossing, fallback) from DIR (default D/B) -> D/select-turn.json
  chain ...                           turn_ttft.py chain (replay one client's recorded request chain; same arguments)

A "request" is one chat completion of tools/app_build.py (the engine's turn), keyed `<task>/<turn>.<request>`.
Restore kinds come from the grid boots' `prefix grid restore=` log lines, else from the restored token count
(`app_build.restore_kind`). Crossing request = predicted grid restore > predicted legacy restore (app_build
`predicted_restore_grid` / `predicted_restore`, the Python copies of src/model.rs `restore_points()` / `checkpoints()`).
"""
import argparse
import gzip
import json
import sys
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "tools"))  # runs under python3 -I
sys.path.insert(0, str(HERE))
import ww_env  # noqa: E402
import app_build  # noqa: E402
import warm_bracket  # noqa: E402  (FATAL: the harness's fatal-line pattern)

MAIN_ARMS = ("L1", "G1", "G2", "L2")
L_ARMS, G_ARMS = ("L1", "L2"), ("G1", "G2")
NOISE = 0.08  # the ±8 % band of the harness (two samples per arm)
# Identity groups: arms whose per-request outputs must match a reference arm. The main arms share one reference (the
# first present of L1, G1, G2, L2); I1 (grid + idle producer, same fixture) is held to the same reference; the
# short-tool-result arms are their own pair (S1 with the idle producer against S0 without).
GROUPS = (("main", MAIN_ARMS + ("I1",)), ("short", ("S0", "S1")))


# --------------------------------------------------------------------------------------------- inputs
def read_text(path: Path) -> str:
    if not path.exists():
        gz = path.with_name(path.name + ".gz")
        if not gz.exists():
            return ""
        path = gz
    if path.suffix == ".gz":
        with gzip.open(path, "rt", errors="replace") as f:
            return f.read()
    return path.read_text(errors="replace")


def read_meta(path: Path) -> dict[str, str]:
    """key=value lines (the driver's per-boot meta file); later lines win."""
    out: dict[str, str] = {}
    for line in read_text(path).splitlines():
        k, sep, v = line.partition("=")
        if sep and k.strip() and " " not in k.strip():
            out[k.strip()] = v.strip()
    return out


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
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def fatal_lines(log: str) -> list[str]:
    return [l for l in log.splitlines() if warm_bracket.FATAL.search(l)]


# ------------------------------------------------------------------------------------------ per request
def request_key(rec: dict[str, Any], row: dict[str, Any]) -> str:
    return f"{app_build.job_name(rec)}/{row['turn']}.{row['request']}"


def turn_rows(records: list[dict[str, Any]], chunk: int = app_build.CHUNK) -> list[dict[str, Any]]:
    """One flat row per request of an app_build run (task records with the log record folded in)."""
    out = []
    for rec in app_build.fold_log(records):
        if "task" not in rec or "rows" not in rec:
            continue
        for i, r in enumerate(rec["rows"]):
            prompt = r.get("prompt_tokens") or 0
            restored = r.get("restored") or 0
            gl = r.get("grid_line")
            pl, pg = r.get("predicted_restore"), r.get("predicted_restore_grid")
            out.append(dict(
                key=request_key(rec, r), task=app_build.job_name(rec), project=rec.get("project"), index=i,
                turn=r["turn"], request=r["request"], prompt=prompt, restored=restored,
                kind=gl["kind"] if gl else app_build.restore_kind(restored, prompt, chunk),
                kind_source="log" if gl else "tokens", rows_saved=gl["rows_saved"] if gl else None,
                log_tokens=(gl or r.get("prefix_line") or {}).get("tokens"), ttft_s=r.get("ttft_s"),
                sha256=r.get("sha256"), pred_legacy=pl, pred_grid=pg,
                crossing=pl is not None and pg is not None and pg > pl,
                output_tokens=r.get("output_tokens"), finish=r.get("finish")))
    return out


def load_arm(out: Path, name: str, chunk: int = app_build.CHUNK) -> dict[str, Any] | None:
    """One boot's directory: meta, app records, flat request rows, /metrics prefix_grid delta, fatal lines."""
    d = out / name
    if not d.is_dir():
        return None
    meta = read_meta(d / "meta")
    recs = jsonl(d / "app.jsonl")
    summ = next((r for r in recs if r.get("summary")), None)
    before, after = load_json(d / "metrics-before.json"), load_json(d / "metrics-after.json")
    pg = app_build.grid_delta(before, after)
    return dict(name=name, meta=meta, rows=turn_rows(recs, chunk), summary=summ,
                errors=[r for r in recs if r.get("error")] + ((summ or {}).get("errors") or []),
                regime=((summ or {}).get("regime") or {}).get("kind"),
                grid_active=((after or {}).get("prefix_grid") or {}).get("active"), prefix_grid=pg,
                fatal=len(fatal_lines(read_text(d / "server.log"))))


# ------------------------------------------------------------------------------------------- selection
def select_cold(rows: list[dict[str, Any]], n: int = 3) -> list[dict[str, Any]]:
    """Up to n crossing requests (predicted grid restore beyond the legacy one) for the cold identity check: requests
    the grid boot confirmed (`restore=grid` line) first, then by predicted rows saved and prompt length; one per task
    before a second from the same task."""
    cands = [r for r in rows if r["crossing"] and r.get("sha256")]
    cands.sort(key=lambda r: (r["kind"] != "grid", -(r["pred_grid"] - r["pred_legacy"]), -r["prompt"], r["key"]))
    picked: list[dict[str, Any]] = []
    tasks: set[str] = set()
    for r in cands:
        if len(picked) < n and r["task"] not in tasks:
            picked.append(r)
            tasks.add(r["task"])
    for r in cands:
        if len(picked) < n and r not in picked:
            picked.append(r)
    return [dict(key=r["key"], task=r["task"], project=r["project"], index=r["index"], prompt=r["prompt"],
                 pred_legacy=r["pred_legacy"], pred_grid=r["pred_grid"], kind=r["kind"], sha256=r["sha256"])
            for r in picked]


def task_start(messages: list[dict[str, Any]], project: str | None) -> int:
    """Index of the task's first user turn: with a session history (app_build v2) the transcript is system + the
    frozen history (which has its own assistant messages) + the task, whose first user turn names the project."""
    if project:
        mark = f"Next task, a new project in /work/projects/{project}."
        for i, m in enumerate(messages):
            if m.get("role") == "user" and isinstance(m.get("content"), str) and m["content"].startswith(mark):
                return i
    return 0


def request_messages(messages: list[dict[str, Any]], index: int, project: str | None = None) -> list[dict[str, Any]]:
    """The messages the task's index-th request sent: the transcript up to the task's index-th assistant message
    (history assistant messages before the task's first user turn are not counted)."""
    seen = 0
    for i, m in enumerate(messages):
        if i < task_start(messages, project):
            continue
        if m.get("role") == "assistant":
            if seen == index:
                return messages[:i]
            seen += 1
    raise ValueError(f"transcript has {seen} assistant messages, request {index} not found")


# ---------------------------------------------------------------------------------------------- identity
def identity(arms: dict[str, dict[str, Any]], cold: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Per-request output hashes across the arms of each group, plus the cold re-sends. Returns per group the
    reference arm, compared arms, per-request status (`same`, `diff`, `missing`) with the first difference per
    (task, arm) (later requests of that task follow a different conversation: `downstream`), and the cold table."""
    res: dict[str, Any] = dict(groups={}, cold=[], diffs=0, missing=0)
    for gname, names in GROUPS:
        present = [n for n in names if n in arms and arms[n]["rows"]]
        if not present:
            continue
        ref = next((n for n in present if n != "I1"), present[0])
        by = {n: {r["key"]: r for r in arms[n]["rows"]} for n in present}
        keys = list(by[ref])
        for n in present:
            keys += [k for k in by[n] if k not in keys]
        table, first, down = [], [], set()
        for k in keys:
            hs = {n: (by[n].get(k) or {}).get("sha256") for n in present}
            task = k.split("/")[0]
            status = {}
            for n in present:
                if n == ref:
                    continue
                if (task, n) in down:
                    status[n] = "downstream"
                elif hs[n] is None or hs[ref] is None:
                    status[n] = "missing"
                elif hs[n] == hs[ref]:
                    status[n] = "same"
                else:
                    status[n] = "diff"
                    down.add((task, n))
                    first.append(dict(key=k, arm=n, ref=ref))
            table.append(dict(key=k, hashes=hs, status=status))
        diffs = sum(s == "diff" for t in table for s in t["status"].values())
        missing = sum(s == "missing" for t in table for s in t["status"].values())
        res["groups"][gname] = dict(ref=ref, arms=present, table=table, first_diffs=first, diffs=diffs,
                                    missing=missing, ok=not diffs and not missing)
        res["diffs"] += diffs
        res["missing"] += missing
    main = {n: {r["key"]: r.get("sha256") for r in arms[n]["rows"]} for n in MAIN_ARMS if n in arms}
    for c in cold or []:
        others = {n: h.get(c["key"]) for n, h in main.items()}
        cold_ok = c.get("restored") == 0
        same = bool(c.get("sha256")) and all(v == c["sha256"] for v in others.values() if v is not None) \
            and any(v is not None for v in others.values())
        status = "not cold" if not cold_ok else "same" if same else "diff" if c.get("sha256") else "missing"
        if c.get("prompt") is not None and c.get("prompt_expected") is not None and c["prompt"] != c["prompt_expected"]:
            status = "prompt mismatch"
        res["cold"].append(dict(c, arms=others, status=status))
        res["diffs"] += status == "diff"
    res["cold_ok"] = bool(res["cold"]) and all(c["status"] == "same" for c in res["cold"])
    res["ok"] = res["diffs"] == 0 and res["missing"] == 0 and res["cold_ok"]
    return res


# ----------------------------------------------------------------------------------------------- compare
def _avg(xs):
    xs = [x for x in xs if x is not None]
    return round(mean(xs), 4) if xs else None


def compare(arms: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Per-request legacy vs grid table (means over the L and G samples present) and per-arm totals."""
    ls, gs = [arms[n] for n in L_ARMS if n in arms], [arms[n] for n in G_ARMS if n in arms]
    ref = (gs or ls or [None])[0]
    rows = []
    if ref is not None:
        idx = {a["name"]: {r["key"]: r for r in a["rows"]} for a in ls + gs}
        for r in ref["rows"]:
            k = r["key"]
            lr = [idx[a["name"]].get(k) for a in ls]
            gr = [idx[a["name"]].get(k) for a in gs]
            lt = _avg([x["ttft_s"] for x in lr if x])
            gt = _avg([x["ttft_s"] for x in gr if x])
            rows.append(dict(key=k, prompt=r["prompt"], crossing=r["crossing"], pred_legacy=r["pred_legacy"],
                             pred_grid=r["pred_grid"],
                             legacy_restore=[x["restored"] if x else None for x in lr],
                             legacy_kind=[x["kind"] if x else None for x in lr],
                             grid_restore=[x["restored"] if x else None for x in gr],
                             grid_kind=[x["kind"] if x else None for x in gr],
                             rows_saved=[x["rows_saved"] if x else None for x in gr],
                             ttft_l=lt, ttft_g=gt,
                             delta=round(gt - lt, 4) if lt is not None and gt is not None else None))
    crossing = {r["key"] for r in rows if r["crossing"]}
    totals = {}
    for name, a in arms.items():
        rs = a["rows"]
        cr = [r["ttft_s"] for r in rs if r["key"] in crossing]
        nc = [r["ttft_s"] for r in rs if r["key"] not in crossing]
        totals[name] = dict(requests=len(rs), ttft_sum=round(sum(r["ttft_s"] or 0 for r in rs), 3),
                            crossing=len(cr), ttft_crossing_mean=_avg(cr), ttft_noncrossing_mean=_avg(nc),
                            restores_grid=sum(r["kind"] == "grid" for r in rs),
                            rows_saved=sum(r["rows_saved"] or 0 for r in rs),
                            restored_sum=sum(r["restored"] for r in rs),
                            computed_sum=sum(max(r["prompt"] - r["restored"], 0) for r in rs))
    return dict(rows=rows, crossing=sorted(crossing), totals=totals)


# ------------------------------------------------------------------------------------------------ guards
def load_guard(d: Path) -> dict[str, Any] | None:
    """A warm_bracket.sh session directory (one control arm, PHASES=c1,25k): hashes and tok/s."""
    if not d.is_dir():
        return None
    sess = load_json(d / "session.json") or {}
    arms = jsonl(d / "arms.jsonl")
    meta = read_meta(d / "guard.meta")
    prime = sess.get("prime_result") or {}
    prime_ok = all(v.get("hashes_ok") for k, v in prime.items() if isinstance(v, dict)) if prime else False
    a = arms[0] if arms else {}
    ph = a.get("phases") or {}
    return dict(dir=d.name, rc=meta.get("rc"), prime_ok=prime_ok, hashes_ok=bool(a.get("hashes_ok")),
                ok=bool(a.get("ok")) and prime_ok, c1_tok_s=(ph.get("c1") or {}).get("median_up_tok_s"),
                c1_step_ms=(ph.get("c1") or {}).get("step_ms"), k25_tok_s=(ph.get("25k") or {}).get("tok_s"),
                xid=(a.get("xid_after", 0) or 0) - (a.get("xid_before", 0) or 0) if a else None)


def guard_check(guards: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Guards pass when every guard boot's hashes match the references (prime, C1 = A1[0], 25k = e0-e2) and, with a
    legacy guard too, the grid guard's c1 and 25k tok/s are within ±8 % of it."""
    if not guards:
        return dict(ok=None, reasons=["no guard run"])
    reasons = [f"{n}: hashes differ or the run failed" for n, g in guards.items() if not g["ok"]]
    g, l = guards.get("guard-G"), guards.get("guard-L")
    if g and l:
        for k in ("c1_tok_s", "k25_tok_s"):
            if g.get(k) and l.get(k) and abs(g[k] / l[k] - 1) > NOISE:
                reasons.append(f"{k} {g[k]} vs legacy {l[k]} outside ±{NOISE:.0%}")
    return dict(ok=not reasons, reasons=reasons)


# ------------------------------------------------------------------------------------------------ verdict
def verdict(arms, ident, cmp, guards) -> dict[str, Any]:
    """stop (Xid or fatal line) > reject (any hash difference) > incomplete (missing arm, failed client, no crossing
    request, no cold check) > promote (crossing TTFT lower on both G samples than on both L samples, non-crossing
    TTFT within +8 % of the worse L sample, guards ok) > no-gain."""
    reasons = []
    faults = [n for n, a in arms.items() if a["fatal"] or int(a["meta"].get("xid_after", 0) or 0)
              != int(a["meta"].get("xid_before", 0) or 0)]
    faults += [n for n, g in guards.items() if g.get("xid")]
    if faults:
        return dict(verdict="stop", reasons=[f"Xid change or fatal line: {', '.join(faults)}"])
    if ident["diffs"]:
        firsts = [f"{d['arm']} {d['key']}" for g in ident["groups"].values() for d in g["first_diffs"]]
        firsts += [f"cold {c['arm']} {c['key']}" for c in ident["cold"] if c["status"] == "diff"]
        return dict(verdict="reject", reasons=[f"output hash difference: {'; '.join(firsts)}"])
    missing = [n for n in MAIN_ARMS if n not in arms or not arms[n]["rows"]]
    if missing:
        reasons.append(f"arms missing or empty: {', '.join(missing)}")
    errs = [n for n, a in arms.items() if a["errors"]]
    if errs:
        reasons.append(f"client errors in {', '.join(errs)}")
    if ident["missing"]:
        reasons.append(f"{ident['missing']} request hashes missing in compared arms")
    if not ident["cold_ok"]:
        bad = [f"{c['key']}: {c['status']}" for c in ident["cold"]] or ["no cold re-send"]
        reasons.append(f"cold identity check incomplete ({'; '.join(bad)})")
    if not cmp["crossing"]:
        reasons.append("no crossing request in the fixture (predicted grid restore never beyond legacy)")
    inert = [n for n in G_ARMS if n in arms and arms[n]["grid_active"] is False]
    if inert:
        reasons.append(f"grid inert on {', '.join(inert)} (/metrics prefix_grid.active false)")
    if reasons:
        return dict(verdict="incomplete", reasons=reasons)
    t = cmp["totals"]
    lc = [t[n]["ttft_crossing_mean"] for n in L_ARMS]
    gc = [t[n]["ttft_crossing_mean"] for n in G_ARMS]
    ln = [t[n]["ttft_noncrossing_mean"] for n in L_ARMS]
    gn = [t[n]["ttft_noncrossing_mean"] for n in G_ARMS]
    gain = all(x is not None for x in lc + gc) and max(gc) < min(lc)
    if not gain:
        reasons.append(f"crossing TTFT not lower on both G samples (G {gc} vs L {lc})")
    if all(x is not None for x in ln + gn) and max(gn) > (1 + NOISE) * max(ln):
        reasons.append(f"non-crossing TTFT regressed (G {gn} vs L {ln}, band +{NOISE:.0%})")
    gchk = guard_check(guards)
    if gchk["ok"] is not True:
        reasons += gchk["reasons"]
    return dict(verdict="promote" if not reasons else "no-gain", reasons=reasons,
                crossing_gain_s=round(mean(lc) - mean(gc), 4) if gain else None)


def collect(out: Path, chunk: int = app_build.CHUNK) -> dict[str, Any]:
    arms = {}
    for d in sorted(out.iterdir()) if out.is_dir() else []:
        if d.is_dir() and (d / "meta").exists() and not d.name.startswith(("K", "guard")):
            a = load_arm(out, d.name, chunk)
            if a is not None:
                arms[d.name] = a
    cold = []
    for d in sorted(out.iterdir()) if out.is_dir() else []:
        if d.is_dir() and d.name.startswith("K"):
            c = load_json(d / "cold.json")
            meta = read_meta(d / "meta")
            if c is None:
                c = dict(arm=d.name, key=meta.get("key"), sha256=None, restored=None, error=meta.get("error", "no result"))
            c["meta"] = meta
            c["fatal"] = len(fatal_lines(read_text(d / "server.log")))
            cold.append(c)
    guards = {d.name: g for d in sorted(out.glob("guard-*")) if (g := load_guard(d)) is not None}
    ident = identity(arms, cold)
    cmp = compare(arms)
    v = verdict(arms, ident, cmp, guards)
    cold_faults = [c["arm"] for c in cold if c["fatal"] or int(c["meta"].get("xid_after", 0) or 0)
                   != int(c["meta"].get("xid_before", 0) or 0)]
    if cold_faults and v["verdict"] != "stop":
        v = dict(verdict="stop", reasons=[f"Xid change or fatal line: {', '.join(cold_faults)}"])
    session = read_meta(out / "session.meta")
    return dict(session=session, chunk=chunk, select=load_json(out / "select.json"),
                arms={n: {k: v_ for k, v_ in a.items() if k != "rows"} for n, a in arms.items()},
                requests={n: a["rows"] for n, a in arms.items()}, identity=ident, compare=cmp, guards=guards,
                guard_check=guard_check(guards), verdict=v)


# ------------------------------------------------------------------------------------------------- report
def _f(x, d=2):
    return "–" if x is None else f"{x:.{d}f}" if isinstance(x, float) else str(x)


def _list(xs):
    xs = [x for x in xs if x is not None]
    return "/".join(str(x) for x in dict.fromkeys(xs)) if xs else "–"


def format_report(s: dict[str, Any]) -> str:
    v = s["verdict"]
    sess = s.get("session") or {}
    out = [f"# Prefix-grid bracket ({sess.get('start', '?')})", "",
           f"Image `{sess.get('image', '?')}`, chunk {s['chunk']}, arms {sess.get('arms', '?')}. "
           f"Plan: [prefix-grid-bracket.md](../../../harness/plans/prefix-grid-bracket.md).", "",
           f"**Verdict: {v['verdict']}**" + (f" (crossing TTFT −{v['crossing_gain_s']:.2f} s per request)"
                                             if v.get("crossing_gain_s") else ""), ""]
    out += [f"- {r}" for r in v.get("reasons", [])]
    out += ["", "## Per request (legacy L1/L2 vs grid G1/G2)", "",
            "| Request | Prompt | Cross | Pred L → G | Legacy restore | Grid restore (kind) | Rows saved | TTFT L s | "
            "TTFT G s | Δ s |", "|---|---:|:-:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in s["compare"]["rows"]:
        out.append(f"| {r['key']} | {r['prompt']} | {'x' if r['crossing'] else ''} | {r['pred_legacy']} → "
                   f"{r['pred_grid']} | {_list(r['legacy_restore'])} | {_list(r['grid_restore'])} "
                   f"({_list(r['grid_kind'])}) | {_list(r['rows_saved'])} | {_f(r['ttft_l'])} | {_f(r['ttft_g'])} | "
                   f"{_f(r['delta'])} |")
    out += ["", "## Totals per arm", "",
            "| Arm | Requests | Σ TTFT s | Crossing | Mean TTFT crossing s | Mean TTFT other s | Grid restores | "
            "Rows saved | Prompt rows computed | /metrics prefix_grid Δ (grid/rows_saved/idle) | Regime |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    for n, t in s["compare"]["totals"].items():
        pg = s["arms"][n].get("prefix_grid") or {}
        pgs = f"{pg.get('restores_grid', '–')}/{pg.get('rows_saved', '–')}/" \
              f"{sum(v_ for k, v_ in pg.items() if k.startswith('idle_restores'))}" if pg else "–"
        out.append(f"| {n} | {t['requests']} | {_f(t['ttft_sum'])} | {t['crossing']} | {_f(t['ttft_crossing_mean'])}"
                   f" | {_f(t['ttft_noncrossing_mean'])} | {t['restores_grid']} | {t['rows_saved']} | "
                   f"{t['computed_sum']} | {pgs} | {s['arms'][n].get('regime') or '–'} |")
    ident = s["identity"]
    out += ["", "## Identity", ""]
    for g, x in ident["groups"].items():
        out.append(f"- {g}: reference {x['ref']}, arms {', '.join(x['arms'])}: {x['diffs']} differing, "
                   f"{x['missing']} missing of {len(x['table'])} requests"
                   + ("; first differences: " + ", ".join(f"{d['arm']} {d['key']}" for d in x['first_diffs'])
                      if x["first_diffs"] else ""))
    out += ["", "| Cold boot | Request | Prompt | Restored (must be 0) | Pred L → G | Cold sha256 | Arms | Status |",
            "|---|---|---:|---:|---:|---|---|---|"]
    for c in ident["cold"]:
        arms_s = ", ".join(f"{n} {'=' if h == c.get('sha256') else '≠' if h else '–'}" for n, h in c["arms"].items())
        out.append(f"| {c.get('arm')} ({c.get('mode', '?')}) | {c.get('key')} | {c.get('prompt', '–')} | "
                   f"{c.get('restored', '–')} | {c.get('pred_legacy', '–')} → {c.get('pred_grid', '–')} | "
                   f"{(c.get('sha256') or '–')[:12]} | {arms_s} | {c['status']} |")
    out += ["", "## Guards (warm_bracket.sh, PRIME=cold, PHASES=c1,25k)", ""]
    if s["guards"]:
        out += ["| Run | Prime hashes | c1/25k hashes | C1 tok/s | C1 step ms | 25k tok/s | Xid Δ |",
                "|---|---|---|---:|---:|---:|---:|"]
        for n, g in s["guards"].items():
            out.append(f"| {n} | {'ok' if g['prime_ok'] else 'DIFF'} | {'ok' if g['hashes_ok'] else 'DIFF'} | "
                       f"{_f(g['c1_tok_s'], 1)} | {_f(g['c1_step_ms'])} | {_f(g['k25_tok_s'], 1)} | {_f(g['xid'])} |")
    else:
        out.append("No guard run.")
    out += ["", "## Boots", "", "| Boot | Env | Boot s | App s | Xid before → after | Fatal lines | rc |",
            "|---|---|---:|---:|---|---:|---|"]
    boots = [(n, a["meta"], a["fatal"]) for n, a in s["arms"].items()]
    boots += [(c.get("arm"), c.get("meta") or {}, c.get("fatal", 0)) for c in ident["cold"]]
    for n, m, fat in boots:
        out.append(f"| {n} | `{m.get('env', '')}` | {m.get('boot_s', '–')} | {m.get('app_s', '–')} | "
                   f"{m.get('xid_before', '?')} → {m.get('xid_after', '?')} | {fat} | {m.get('rc', '?')} |")
    out += ["", f"Session: start {sess.get('start', '?')}, end {sess.get('end', '?')}, xid {sess.get('xid_before', '?')}"
            f" → {sess.get('xid_after', '?')}.", ""]
    return "\n".join(out)


# -------------------------------------------------------------------------------------------------- main
def cmd_select(a) -> int:
    out = Path(a.out)
    for name in ("G1", "G2"):
        arm = load_arm(out, name, a.chunk)
        if arm and arm["rows"]:
            sel = select_cold(arm["rows"], a.n)
            summ = arm["summary"] or {}
            doc = dict(source=name, settings=summ.get("settings") or {}, requests=sel)
            (out / "select.json").write_text(json.dumps(doc, indent=1))
            print(f"select: {len(sel)} crossing request(s) from {name}: {', '.join(r['key'] for r in sel) or 'none'}")
            return 0 if sel else 3
    print("select: no G1/G2 app records", file=sys.stderr)
    return 2


def cmd_cold(a) -> int:
    out = Path(a.out)
    doc = load_json(out / "select.json") or {}
    sel = (doc.get("requests") or [])
    if a.index >= len(sel):
        print(f"cold: no selected request {a.index}", file=sys.stderr)
        return 2
    s = sel[a.index]
    st = doc.get("settings") or {}
    tr = load_json(out / doc["source"] / "transcripts" / f"{s['project']}.json")
    if not tr:
        print(f"cold: no transcript for {s['project']}", file=sys.stderr)
        return 2
    messages = request_messages(tr["messages"], s["index"], s.get("project"))
    key = ww_env.client_key(a.base)
    extra = app_build.request_extra(SimpleNamespace(thinking=st.get("thinking", "on"), effort=st.get("effort")))
    sampler = (lambda: app_build.metrics(a.base, key))
    o = app_build.request(a.base, key, messages, st.get("max_tokens", 8192), a.model or ww_env.model_id(), extra,
                          sampler)
    r = app_build.row(o)
    rec = dict(arm=a.arm, mode=a.mode, key=s["key"], sha256=app_build.output_digest([o]), restored=r["restored"] or 0,
               prompt=r["prompt_tokens"], prompt_expected=s["prompt"], ttft_s=r["ttft_s"],
               output_tokens=r["output_tokens"], finish=r["finish"], pred_legacy=s["pred_legacy"],
               pred_grid=s["pred_grid"], source_sha256=s["sha256"],
               prefix_grid=app_build.grid_delta(o.get("m0"), o.get("m1")))
    d = out / a.arm
    d.mkdir(parents=True, exist_ok=True)
    (d / "cold.json").write_text(json.dumps(rec, indent=1))
    same = rec["sha256"] == s["sha256"]
    print(f"cold {a.arm}: {s['key']} restored={rec['restored']} sha256 {'=' if same else '!='} {doc['source']}")
    return 0


def cmd_report(a) -> int:
    out = Path(a.out)
    s = collect(out, a.chunk)
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    (out / "report.md").write_text(format_report(s))
    print(f"verdict: {s['verdict']['verdict']}" + "".join(f"\n  - {r}" for r in s["verdict"].get("reasons", [])))
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["chain"]:
        import turn_ttft
        return turn_ttft.main(argv)
    if argv[:1] == ["select"] and "--kind" in argv and argv[argv.index("--kind") + 1:][:1] == ["turn"]:
        import turn_ttft
        sp = argparse.ArgumentParser(prog="prefix_grid.py select --kind turn")
        sp.add_argument("--kind")
        sp.add_argument("--out", required=True)
        sp.add_argument("--src", default="")
        sp.add_argument("--steps", default="g1,g2")
        x = sp.parse_args(argv[1:])
        return turn_ttft.main(["select", "--src", x.src or str(Path(x.out) / "B"), "--steps", x.steps,
                               "--out", str(Path(x.out) / "select-turn.json")])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("scan")
    p.add_argument("log")
    for name in ("select", "cold", "report"):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True)
        p.add_argument("--chunk", type=int, default=app_build.CHUNK)
        if name == "select":
            p.add_argument("--n", type=int, default=3)
            p.add_argument("--kind", choices=["grid"], default="grid")
        if name == "cold":
            p.add_argument("--index", type=int, required=True)
            p.add_argument("--arm", required=True)
            p.add_argument("--mode", default="grid")
            p.add_argument("--base", default=ww_env.base_url())
            p.add_argument("--model", default="")
    a = ap.parse_args(argv)
    if a.cmd == "scan":
        print(len(fatal_lines(read_text(Path(a.log)))))
        return 0
    return dict(select=cmd_select, cold=cmd_cold, report=cmd_report)[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
