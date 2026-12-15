#!/usr/bin/env python3
"""turn_ttft_report.py DIR: tables and verdict of a turn_ttft.sh session (plans/turn-ttft-bracket.md sections 3-6).

Reads DIR/<boot>/ (meta, <step>.jsonl app_build runs and chain re-sends, <step>.meta, <step>.metrics-{before,after}
.json, <step>.engine.log.gz, resend-*.json), DIR/guard-*/ (warm_bracket.sh sessions) and DIR/select-turn.json; writes
DIR/report.md and DIR/summary.json and prints the verdict line. Per boot and step: the per-class table (first / tool /
user / repeat: TTFT mean / median / p90, Σ TTFT, tail rows, restores at a turn clip); per arm and seed base (t1 =
t1a + t1b, t2 = t2a + t2b, g = g1 + g2) the same over both halves plus `/metrics` deltas (restores_turn,
turn_rows_saved, turn_clips, stores per request, RAM tier); the paired chain re-send (B - L per request, per half); the
identity gates (flag-off hashes = turn_ttft.GREEDY_REF, cold / seeded re-sends, C3 vs solo, chain determinism, guards, idle);
the co-criteria and the kill rule (section 6).
"""
import hashlib
import json
import re
import sys
from pathlib import Path
from statistics import mean, median
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import turn_ttft as tt  # noqa: E402
import prefix_grid  # noqa: E402  (read_meta, load_guard, scan)

app_build = tt.app_build
PAIR_BAR_S = 0.3          # paired mean gain B - L needed on each half
TOOL_MEDIAN_ROWS = 1000   # `tool` recomputed rows median bar
TOOL_MEDIAN_TTFT_S = 0.5  # `tool` median TTFT bar
TURN_SHARE = 0.8          # restores_turn share of eligible tool requests
K_BAR_S = 0.3             # K cold re-send TTFT minus KL
B5_MARGIN_S = 0.03
P95_BAND, NOISE = 0.10, 0.08
SEEDS = dict(g=("g1", "g2"), t1=("t1a", "t1b"), t2=("t2a", "t2b"))
APP_STEPS = ("g1", "g2", "t1a", "t1b", "t2a", "t2b", "c3a", "c3b", "solo1a", "solo1b", "solo2a", "solo2b", "idle1",
             "idle2", "def1a", "def1b", "def2a", "def2b")


def _f(x, d=3):
    return "–" if x is None else f"{x:.{d}f}" if isinstance(x, float) else str(x)


def arm_of(meta: dict[str, str], name: str) -> str:
    return meta.get("arm") or name.split("-")[0]


def metric_path(m, path):
    for k in path.split("."):
        if not isinstance(m, dict):
            return None
        m = m.get(k)
    return m


def mdelta(m0, m1) -> dict[str, Any]:
    """The `/metrics` counters the plan reads, after - before (gauges: after)."""
    out = {}
    for k in ("restores_turn", "turn_rows_saved", "turn_clips", "idle_restores_turn", "idle_turn_rows_saved",
              "restores_grid", "restores_last_compute", "restores_last_prefix", "rows_saved"):
        a, b = metric_path(m0, f"prefix_grid.{k}"), metric_path(m1, f"prefix_grid.{k}")
        if isinstance(b, (int, float)):
            out[k] = b - (a or 0)
    for k, p in (("store_bytes", "prompt_rebalance.prefix_store_async_bytes"),
                 ("requests", "requests_started"), ("idle_tool_prefill_tokens", "idle_tool_prefill_tokens")):
        a, b = metric_path(m0, p), metric_path(m1, p)
        if isinstance(b, (int, float)):
            out[k] = b - (a or 0)
    for k, p in (("ram_bytes", "prefix_tier.ram_bytes"), ("disk_bytes", "prefix_tier.disk_bytes"),
                 ("turn_min_gap", "prefix_grid.turn_min_gap")):
        v = metric_path(m1, p)
        if v is not None:
            out[k] = v
    if out.get("requests") and out.get("store_bytes") is not None:
        out["store_bytes_per_request"] = round(out["store_bytes"] / out["requests"])
    return out


# ------------------------------------------------------------------------------------------------- inputs
def load_step(d: Path, step: str) -> dict[str, Any] | None:
    p = d / f"{step}.jsonl"
    if not p.exists():
        return None
    recs = tt.jsonl(p)
    rows = tt.classify(recs, tt.read_text(d / f"{step}.engine.log") or None, source=f"{d.name}/{step}")
    summ = tt.summary_of(recs) or {}
    m0, m1 = tt.load_json(d / f"{step}.metrics-before.json"), tt.load_json(d / f"{step}.metrics-after.json")
    tasks = [r for r in app_build.fold_log(recs) if "task" in r and "rows" in r]
    return dict(step=step, rows=rows, summary=summ, meta=prefix_grid.read_meta(d / f"{step}.meta"),
                hashes={(r.get("client", 0), app_build.job_name(r)): r.get("sha256") for r in tasks},
                errors=[r for r in recs if r.get("error")] + (summ.get("errors") or []),
                metrics=mdelta(m0, m1), chain=bool(summ.get("chain")), decode_tok_s=summ.get("decode_tok_s"))


def load_session(out: Path) -> dict[str, Any]:
    boots = {}
    for d in sorted(p for p in out.iterdir() if p.is_dir()) if out.is_dir() else []:
        if not (d / "meta").exists() or d.name.startswith("guard-"):
            continue
        meta = prefix_grid.read_meta(d / "meta")
        steps = {}
        for p in sorted(d.glob("*.jsonl")):
            s = load_step(d, p.name[:-len(".jsonl")])
            if s is not None:
                steps[s["step"]] = s
        resends = {p.name[len("resend-"):-len(".json")]: tt.load_json(p) for p in sorted(d.glob("resend-*.json"))}
        for label, r in resends.items():
            if r:  # prompt steps of the re-send and of its source request (gate 2c compares decode steps)
                r["prefill_steps"] = prompt_steps(tt.read_text(d / f"resend-{label}.engine.log"), r.get("prompt"),
                                                r.get("restored") or 0)
                src = r.get("src")
                r["source_prefill_steps"] = prompt_steps(
                    tt.read_text(Path(src + ".engine.log")), r.get("prompt"), None) if src else None
        boots[d.name] = dict(name=d.name, arm=arm_of(meta, d.name), meta=meta, steps=steps,
                             resends={k: v for k, v in resends.items() if v})
    guards = {d.name: g for d in sorted(out.glob("guard-*")) if (g := prefix_grid.load_guard(d)) is not None}
    for d in sorted(out.glob("guard-*")):
        if d.name in guards:
            gm = prefix_grid.read_meta(d / "guard.meta")
            a = (tt.jsonl(d / "arms.jsonl") or [{}])[0]
            guards[d.name]["mem_available_after"] = gm.get("mem_available_after")
            guards[d.name]["c6_step_ms"] = ((a.get("phases") or {}).get("c6") or {}).get("step_ms")
    return dict(session=prefix_grid.read_meta(out / "session.meta"), boots=boots, guards=guards,
                select=tt.load_json(out / "select-turn.json"))


# ---------------------------------------------------------------------------------------------- analyses
def by_arm(boots, arm) -> list[dict[str, Any]]:
    """Boots of one arm whose steps are planning runs (the main boot first: name == arm)."""
    bs = [b for b in boots.values() if b["arm"] == arm]
    return sorted(bs, key=lambda b: (b["name"] != arm, b["name"]))


def seed_rows(boots, arm, seed) -> list[dict[str, Any]] | None:
    """The rows of one arm's seed base (both halves), from the first boot of the arm that ran both."""
    for b in by_arm(boots, arm):
        steps = [b["steps"].get(s) for s in SEEDS[seed]]
        if all(steps) and not any(s["chain"] for s in steps):
            return [r for s in steps for r in s["rows"]]
    return None


def eligible_tool(r, gap=1024) -> bool:
    """A `tool` request the turn-step lever can restore at its clip: the previous request's last_prefix is below
    this prompt and at least `gap` above the chunk multiple below the prompt (the previous clip is taken as that
    multiple: an upper bound of eligibility, so the share is a lower bound)."""
    if r["structural"] != "tool" or r["prev_last_prefix"] is None:
        return False
    lc = (r["prompt"] - 1) // tt.CHUNK * tt.CHUNK
    return r["prev_last_prefix"] < r["prompt"] and r["prev_last_prefix"] - lc >= gap


def arm_table(boots) -> dict[str, dict[str, Any]]:
    out = {}
    for arm in sorted({b["arm"] for b in boots.values()}):
        for seed in SEEDS:
            rows = seed_rows(boots, arm, seed)
            if not rows:
                continue
            tool = [r for r in rows if r["structural"] == "tool"]
            elig = [r for r in tool if eligible_tool(r)]
            tool_rows = [r["tail"] for r in tool]
            tool_ttft = [r["ttft_s"] for r in tool if r["ttft_s"] is not None]
            narrow = [r["prefill_s"] for r in tool if r.get("prefill_s") is not None]
            ms = [b["steps"][s]["metrics"] for b in by_arm(boots, arm) for s in SEEDS[seed] if s in b["steps"]][:2]
            out[f"{arm}/{seed}"] = dict(
                arm=arm, seed=seed, classes=tt.class_stats(rows), fit=tt.fit(rows),
                tool_rows_median=median(tool_rows) if tool_rows else None,
                tool_ttft_median=round(median(tool_ttft), 4) if tool_ttft else None,
                tool_prefill_s_median=round(median(narrow), 4) if narrow else None,
                eligible=len(elig), eligible_turn=sum(r["kind"] == "turn" for r in elig),
                turn_share=round(sum(r["kind"] == "turn" for r in elig) / len(elig), 3) if elig else None,
                metrics={k: sum((m.get(k) or 0) for m in ms) for k in ("restores_turn", "turn_rows_saved",
                                                                       "turn_clips", "store_bytes", "requests")},
                store_bytes_per_request=round(sum(m.get("store_bytes") or 0 for m in ms)
                                              / max(sum(m.get("requests") or 0 for m in ms), 1)),
                ram_bytes=[m.get("ram_bytes") for m in ms])
    return out


def pairs(boots) -> dict[str, Any]:
    """Paired chain re-sends: <L>-pair and <B>-pair boots, steps pair-a / pair-b (B's t1a / t1b re-sent)."""
    lb, bb = next(iter(by_arm_pair(boots, "L")), None), next(iter(by_arm_pair(boots, "B")), None)
    out = {}
    for half in ("a", "b"):
        s = f"pair-{half}"
        if lb and bb and s in lb["steps"] and s in bb["steps"]:
            out[half] = tt.pair(lb["steps"][s]["rows"], bb["steps"][s]["rows"])
            out[half]["hashes_b_vs_source"] = chain_identity(bb["steps"][s])
    return out


def by_arm_pair(boots, arm):
    return [b for b in boots.values() if b["arm"] == arm and any(s.startswith("pair-") for s in b["steps"])]


def chain_identity(step) -> dict[str, int]:
    rows = step["rows"]
    same = sum(1 for r in rows if r.get("sha256") and r["sha256"] == r.get("source_sha256"))
    return dict(requests=len(rows), same=same)


def combined_sha(hashes: dict[str, str]) -> str | None:
    """The planning C1 session sha256 (app_build summary: sha256 over the per-task sha256s in task order)."""
    if any(t not in hashes for t in tt.TASK_REFS):
        return None
    return hashlib.sha256("".join(hashes[t] for t in app_build.PLANNING_IDS).encode()).hexdigest()


STEP_RE = re.compile(r"prefill-timing pos=\d+ rows=\d+ .*?prompt=(\d+) reused=(\d+)")


def prompt_steps(log: str, prompt: int | None, reused: int | None) -> int | None:
    """Prompt steps of one request in an engine log: `prefill-timing` lines (WW_PREFILL_TIMING=1, one per step) with
    its prompt length and `reused` (None: the largest reused value logged for that prompt, i.e. the restored source
    request). None without such lines."""
    if not log or not prompt:
        return None
    by: dict[int, int] = {}
    for m in STEP_RE.finditer(log):
        if int(m.group(1)) == prompt:
            by[int(m.group(2))] = by.get(int(m.group(2)), 0) + 1
    if not by:
        return None
    return by.get(reused) if reused is not None else by[max(by)]


def decode_steps(batch: int | None, prompt_steps_: int | None) -> int | None:
    return batch - prompt_steps_ if batch is not None and prompt_steps_ is not None else None


def gate_flag_off(boots) -> dict[str, Any]:
    """Gate 1: L's g1 + g2 per-task hashes = the planning C1 greedy reference."""
    b = next(iter(by_arm(boots, "L")), None)
    if not b or not all(s in b["steps"] for s in ("g1", "g2")):
        return dict(ok=None, reason="L g1/g2 missing")
    hs = {t: h for s in ("g1", "g2") for (c, t), h in b["steps"][s]["hashes"].items() if c == 0}
    per = {t: dict(sha=(hs.get(t) or "")[:12], ref=ref, ok=(hs.get(t) or "").startswith(ref))
           for t, ref in tt.TASK_REFS.items()}
    sha = combined_sha(hs)
    ok = bool(sha) and sha.startswith(tt.GREEDY_REF) and all(x["ok"] for x in per.values())
    return dict(ok=ok, sha=(sha or "")[:12], ref=tt.GREEDY_REF, tasks=per)


def gate_cold(boots, sel) -> dict[str, Any]:
    """Gate 2: every K re-send is cold (restored 0), its sha = the B request it re-sends, clips >= 1 on >= 2 picks;
    greedy picks: B's batch steps = K's; the seeded pair (B-seed restored vs K-seed cold) has the same sha."""
    rows, problems = [], []
    for b in boots.values():
        for label, r in b["resends"].items():
            rows.append(dict(boot=b["name"], arm=b["arm"], label=label, **{k: r.get(k) for k in (
                "key", "restored", "ttft_s", "sha256", "source_sha256", "status", "batch_steps", "source_batch_steps",
                "temperature", "seed", "prompt", "prompt_expected", "prefill_steps", "source_prefill_steps")},
                decode_steps=decode_steps(r.get("batch_steps"), r.get("prefill_steps")),
                source_decode_steps=decode_steps(r.get("source_batch_steps"), r.get("source_prefill_steps")),
                clips=(r.get("clips_line") or {}).get("clips"), kind=(r.get("grid_line") or {}).get("kind")))
    k = [r for r in rows if r["arm"] == "K" and not r["temperature"]]
    for r in k:
        if r["restored"] != 0:
            problems.append(f"{r['boot']} {r['key']}: restored {r['restored']} (not cold)")
        if r["sha256"] != r["source_sha256"]:
            problems.append(f"{r['boot']} {r['key']}: sha differs from B's restored run")
        # batch steps include the prompt steps (the cold re-send has more of them): compare decode steps
        if r["decode_steps"] is not None and r["source_decode_steps"] is not None:
            if r["decode_steps"] != r["source_decode_steps"]:
                problems.append(f"{r['boot']} {r['key']}: decode steps {r['decode_steps']} vs B's "
                                f"{r['source_decode_steps']}")
        elif r["batch_steps"] is not None and r["source_batch_steps"] is not None \
                and r["batch_steps"] != r["source_batch_steps"]:
            problems.append(f"{r['boot']} {r['key']}: batch steps {r['batch_steps']} vs B's {r['source_batch_steps']}"
                            " (no prefill-timing lines to separate the prompt steps)")
    if k and sum((r["clips"] or 0) >= 1 for r in k) < min(2, len(k)):
        problems.append("fewer than two K picks logged `prefix turn clips=N` with N >= 1")
    seeded = {r["arm"]: r for r in rows if r["temperature"]}
    if "B" in seeded and "K" in seeded and seeded["B"]["sha256"] != seeded["K"]["sha256"]:
        problems.append("seeded T = 1 re-send: sha on B (restored) != on K (cold)")
    if "B" in seeded and not seeded["B"]["restored"]:
        problems.append("seeded re-send on B did not restore (no clip restore to compare)")
    kl = {r["key"]: r for r in rows if r["arm"] == "KL" and not r["temperature"]}
    cost = [dict(key=r["key"], k=r["ttft_s"], kl=kl[r["key"]]["ttft_s"],
                 delta=round(r["ttft_s"] - kl[r["key"]]["ttft_s"], 4)) for r in k
            if r["key"] in kl and r["ttft_s"] is not None and kl[r["key"]]["ttft_s"] is not None]
    want = [p["key"] for p in (sel or {}).get("requests") or []]
    missing = [x for x in want if x not in {r["key"] for r in k}]
    return dict(ok=None if not k else not problems, rows=rows, problems=problems, k_vs_kl=cost,
                missing_picks=missing, seeded=seeded)


def gate_c3(boots) -> dict[str, Any]:
    """Gate 4: B-C3 per-client task hashes = B-solo (clients 1, 2) and B g1/g2 (client 0)."""
    c3 = next((b for b in boots.values() if b["name"].endswith("C3") or "c3a" in b["steps"]), None)
    if not c3:
        return dict(ok=None)
    ref: dict[tuple, str] = {}
    for b in boots.values():
        for s, st in b["steps"].items():
            if st["chain"]:
                continue
            if b["arm"] == "B" and s in ("g1", "g2"):
                ref.update({(0, t): h for (c, t), h in st["hashes"].items()})
            if s.startswith("solo"):
                cl = int(s[4])
                ref.update({(cl, t): h for (c, t), h in st["hashes"].items()})
    got = {k: h for s in ("c3a", "c3b") if s in c3["steps"] for k, h in c3["steps"][s]["hashes"].items()}
    cmp_ = [(k, got[k] == ref[k]) for k in got if k in ref]
    return dict(ok=bool(cmp_) and all(x for _, x in cmp_), same=sum(x for _, x in cmp_), compared=len(cmp_),
                total=len(got))


def gate_idle(boots) -> dict[str, Any]:
    i = next(iter(by_arm(boots, "I")), None)
    if not i:
        return dict(ok=None)
    tokens = sum((i["steps"][s]["metrics"].get("idle_tool_prefill_tokens") or 0) for s in ("idle1", "idle2")
                 if s in i["steps"])
    idle_restores = sum((i["steps"][s]["metrics"].get("idle_restores_turn") or 0) for s in ("idle1", "idle2")
                        if s in i["steps"])
    cold = [r for b in boots.values() if b["arm"] == "I" for r in b["resends"].values()]
    ok = tokens > 0 and all(r.get("status") == "same" and r.get("restored") == 0 for r in cold)
    return dict(ok=ok, idle_tool_prefill_tokens=tokens, idle_restores_turn=idle_restores,
                cold=[dict(key=r.get("key"), restored=r.get("restored"), status=r.get("status")) for r in cold])


def guards_check(guards) -> dict[str, Any]:
    if not guards:
        return dict(ok=None, reasons=["no guard run"])
    reasons = [f"{n}: hashes differ or the run failed" for n, g in guards.items() if not g["ok"]]
    for ph, key in (("c1", "c1_tok_s"), ("c6", "c6_step_ms"), ("25k", "k25_tok_s")):
        b, l = guards.get(f"guard-B-{ph}"), guards.get(f"guard-L-{ph}")
        if b and l and b.get(key) and l.get(key) and abs(b[key] / l[key] - 1) > NOISE:
            reasons.append(f"{ph} {key} B {b[key]} vs L {l[key]} outside ±{NOISE:.0%}")
    return dict(ok=not reasons, reasons=reasons)


def default_set(boots) -> dict[str, Any]:
    """Σ TTFT of the default-set splits on B vs Lg, and the other client's C2 TTFT p95."""
    res = {}
    for arm in ("B", "Lg"):
        b = next((x for x in boots.values() if x["arm"] == arm and "def1a" in x["steps"]), None)
        if not b:
            continue
        s1 = [r for s in ("def1a", "def1b") if s in b["steps"] for r in b["steps"][s]["rows"]]
        s2 = [r for s in ("def2a", "def2b") if s in b["steps"] for r in b["steps"][s]["rows"]]
        other = [r["ttft_s"] for r in s2 if r["client"] != 0 and r["ttft_s"] is not None]
        res[arm] = dict(c1_ttft_sum=round(sum(r["ttft_s"] or 0 for r in s1), 3),
                        c2_ttft_sum=round(sum(r["ttft_s"] or 0 for r in s2), 3),
                        c2_other_p95=tt.pct(other, 95))
    if "B" in res and "Lg" in res:
        b, l = res["B"], res["Lg"]
        res["ok"] = b["c1_ttft_sum"] <= l["c1_ttft_sum"] and (
            b["c2_other_p95"] is None or l["c2_other_p95"] is None or b["c2_other_p95"] <= (1 + P95_BAND) * l["c2_other_p95"])
    return res


# ------------------------------------------------------------------------------------------------ verdict
def faults(s) -> list[str]:
    out = []
    for b in s["boots"].values():
        m = b["meta"]
        if m.get("fault") or (m.get("xid_after") and m.get("xid_before") and m["xid_after"] != m["xid_before"]) \
                or m.get("fatal", "0") not in ("0", ""):
            out.append(f"{b['name']} (Xid {m.get('xid_before')} -> {m.get('xid_after')}, fatal {m.get('fatal')})")
    out += [f"{n} (Xid)" for n, g in s["guards"].items() if g.get("xid")]
    return out


def verdict(s, arms, pr, g1, g2, g4, g6, gd, ds) -> dict[str, Any]:
    reasons = []
    f = faults(s)
    if f or s["session"].get("fault"):
        return dict(verdict="stop", reasons=[f"Xid change or fatal line: {', '.join(f) or s['session'].get('fault')}"])
    if g1["ok"] is False:
        return dict(verdict="stop", reasons=[f"gate 1: flag-off planning sha {g1['sha']} != {g1['ref']}"])
    for name, g in (("gate 2 (cold / seeded re-sends)", g2), ("gate 4 (C3 vs solo)", g4), ("gate 6 (idle)", g6)):
        if g.get("ok") is False:
            return dict(verdict="stop", reasons=[f"{name}: " + ("; ".join(g.get("problems") or []) or "failed")])
    if gd.get("ok") is False:
        return dict(verdict="stop", reasons=["gate 5 (guards): " + "; ".join(gd["reasons"])])
    missing = [x for x in ("L/t1", "L/t2", "B/t1", "B/t2") if x not in arms]
    if missing:
        reasons.append(f"missing arm runs: {', '.join(missing)}")
    if set(pr) != {"a", "b"}:
        reasons.append("paired chain re-send missing (pair-a and pair-b on L-pair and B-pair)")
    if g1["ok"] is None:
        reasons.append("gate 1 not run (L g1/g2)")
    if g2["ok"] is None:
        reasons.append("gate 2 not run (K re-sends)")
    if reasons:
        return dict(verdict="incomplete", reasons=reasons)
    kill = []
    for half, p in pr.items():
        if p["gain_s"] is None or p["gain_s"] < PAIR_BAR_S:
            kill.append(f"paired gain {p['gain_s']} s < {PAIR_BAR_S} s on half {half}")
    for seed in ("t1", "t2"):
        a = arms[f"B/{seed}"]
        if a["tool_rows_median"] is None or a["tool_rows_median"] > TOOL_MEDIAN_ROWS:
            kill.append(f"B {seed}: tool recomputed rows median {a['tool_rows_median']} > {TOOL_MEDIAN_ROWS}")
        if a["turn_share"] is None or a["turn_share"] < TURN_SHARE:
            kill.append(f"B {seed}: restores_turn {a['eligible_turn']}/{a['eligible']} of eligible tool requests "
                        f"< {TURN_SHARE:.0%}")
        if a["tool_ttft_median"] is None or a["tool_ttft_median"] > TOOL_MEDIAN_TTFT_S:
            kill.append(f"B {seed}: tool median TTFT {a['tool_ttft_median']} s > {TOOL_MEDIAN_TTFT_S} s")
        ft = arms.get(f"L/{seed}", {}).get("fit") or dict(intercept_s=0.316, slope_ms_per_row=0.0966)
        bar = ft["intercept_s"] + ft["slope_ms_per_row"] * TOOL_MEDIAN_ROWS / 1000
        if a["tool_prefill_s_median"] is not None and a["tool_prefill_s_median"] > bar:
            kill.append(f"B {seed}: tool engine prefill median {a['tool_prefill_s_median']} s above the < 1,000-row "
                        f"branch ({bar:.3f} s)")
    worst = [c for c in g2["k_vs_kl"] if c["delta"] > K_BAR_S]
    if worst:
        kill.append("K re-sends > +0.3 s vs KL: " + ", ".join(f"{c['key']} +{c['delta']:.2f}" for c in worst))
    if ds.get("ok") is False:
        kill.append("default set: Σ TTFT or the other client's C2 p95 worse than Lg")
    if gd.get("ok") is not True:
        kill += [f"guards: {r}" for r in gd.get("reasons") or ["not run"]]
    if kill:
        return dict(verdict="reject", reasons=kill)
    out = dict(verdict="promote candidate", reasons=[])
    if "B5/t1" in arms and "B5/t2" in arms:
        better = all(arms[f"B5/{s}"]["classes"]["all"]["ttft_mean"] < arms[f"B/{s}"]["classes"]["all"]["ttft_mean"]
                     - B5_MARGIN_S for s in ("t1", "t2"))
        out["reasons"].append(f"B5 {'preferred' if better else 'not preferred'} over B (> {B5_MARGIN_S} s on both seed bases)")
    return out


def collect(out: Path) -> dict[str, Any]:
    s = load_session(out)
    boots = s["boots"]
    arms = arm_table(boots)
    pr = pairs(boots)
    g1, g2, g4, g6 = gate_flag_off(boots), gate_cold(boots, s["select"]), gate_c3(boots), gate_idle(boots)
    gd, ds = guards_check(s["guards"]), default_set(boots)
    v = verdict(s, arms, pr, g1, g2, g4, g6, gd, ds)
    per_step = {f"{b['name']}/{st}": dict(classes=tt.class_stats(x["rows"]), metrics=x["metrics"],
                                          decode_tok_s=x["decode_tok_s"], chain=x["chain"], meta=x["meta"])
                for b in boots.values() for st, x in b["steps"].items()}
    return dict(session=s["session"], boots={n: dict(arm=b["arm"], meta=b["meta"], steps=sorted(b["steps"]))
                                             for n, b in boots.items()},
                per_step=per_step, arms=arms, pair=pr, gates=dict(flag_off=g1, cold=g2, c3=g4, idle=g6),
                guards=s["guards"], guard_check=gd, default_set=ds, select=s["select"], verdict=v)


# ------------------------------------------------------------------------------------------------- report
def class_lines(cs) -> list[str]:
    out = []
    for c, x in cs.items():
        out.append(f"| {c} | {x['n']} | {_f(x['ttft_mean'])} / {_f(x['ttft_median'])} / {_f(x['ttft_p90'])} | "
                   f"{_f(x['ttft_sum'], 2)} | {_f(x['tail_mean'], 0)} / {x['tail_median']} | {x['restored_turn']} |")
    return out


def format_report(r) -> str:
    v = r["verdict"]
    sess = r["session"]
    out = [f"# Turn-TTFT bracket ({sess.get('start', '?')})", "",
           f"Image `{sess.get('image', '?')}`. Plan: [turn-ttft-bracket.md](../../../harness/plans/turn-ttft-bracket.md).",
           "", f"**Verdict: {v['verdict']}**", ""] + [f"- {x}" for x in v["reasons"]]
    out += ["", "## Arms per seed base (both halves)", "",
            "| Arm/seed | Class | n | TTFT mean / median / p90 s | Σ TTFT s | Tail mean / median | Turn restores |",
            "|---|---|---:|---|---:|---|---:|"]
    for k, a in r["arms"].items():
        out += [f"| {k} " + line for line in class_lines(a["classes"])]
    out += ["", "| Arm/seed | tool rows median | tool TTFT median s | tool prefill s median | eligible tool → turn "
            "restores | /metrics restores_turn / turn_rows_saved / turn_clips | stores B/request | fit |",
            "|---|---:|---:|---:|---|---|---:|---|"]
    for k, a in r["arms"].items():
        m, ft = a["metrics"], a["fit"]
        out.append(f"| {k} | {a['tool_rows_median']} | {_f(a['tool_ttft_median'])} | {_f(a['tool_prefill_s_median'])}"
                   f" | {a['eligible_turn']}/{a['eligible']} ({_f(a['turn_share'])}) | {m['restores_turn']} / "
                   f"{m['turn_rows_saved']} / {m['turn_clips']} | {a['store_bytes_per_request']} | "
                   + (f"{ft['intercept_s']:.3f} s + {ft['slope_ms_per_row']:.4f} ms/row" if ft else "–") + " |")
    out += ["", "## Paired chain re-send (B's t1a / t1b on fresh L and B boots; B − L per request)", ""]
    for half, p in r["pair"].items():
        out.append(f"- half {half}: n {p['n']}, mean Δ {_f(p['mean_delta'])} s (gain {_f(p['gain_s'])} s), median Δ "
                   f"{_f(p['median_delta'])} s; " + ", ".join(f"{c} {_f(x['mean_delta'])} s (n {x['n']})"
                                                         for c, x in p["per_class"].items())
                   + f"; B re-send = B source output {p['hashes_b_vs_source']['same']}/{p['hashes_b_vs_source']['requests']}")
    if not r["pair"]:
        out.append("Not run.")
    g = r["gates"]
    out += ["", "## Identity gates", "",
            f"1. Flag off (L g1 + g2): {g['flag_off'].get('sha', '–')} vs `{tt.GREEDY_REF}` → "
            f"{ {True: 'ok', False: 'DIFF', None: 'not run'}[g['flag_off']['ok']] }"
            + ("; " + ", ".join(f"{t.split('-', 1)[1]} {x['sha']} {'=' if x['ok'] else '≠'} {x['ref']}"
                                for t, x in g['flag_off']['tasks'].items()) if g["flag_off"].get("tasks") else ""),
            f"2. Cold / seeded re-sends: {({True: 'ok', False: 'FAIL', None: 'not run'})[g['cold']['ok']]}"
            + ("; " + "; ".join(g["cold"]["problems"]) if g["cold"]["problems"] else ""),
            f"4. C3 vs solo: {g['c3'].get('same', '–')}/{g['c3'].get('compared', '–')} same "
            f"({ {True: 'ok', False: 'FAIL', None: 'not run'}[g['c3']['ok']] })",
            f"5. Guards: {({True: 'ok', False: 'FAIL', None: 'not run'})[r['guard_check']['ok']]}"
            + ("; " + "; ".join(r["guard_check"]["reasons"]) if r["guard_check"]["reasons"] else ""),
            f"6. Idle replay: { {True: 'ok', False: 'FAIL', None: 'not run'}[g['idle']['ok']] }"
            + (f", idle_tool_prefill_tokens {g['idle']['idle_tool_prefill_tokens']}" if g["idle"].get("ok") is not None else ""),
            "", "| Boot | Re-send | Request | Restored | Kind | Clips | TTFT s | sha = source | Batch steps (source) | Decode steps (source) | Status |",
            "|---|---|---|---:|---|---:|---:|:-:|---|---|---|"]
    for x in g["cold"]["rows"]:
        out.append(f"| {x['boot']} | {x['label']} | {x['key']} | {x['restored']} | {x['kind'] or '–'} | "
                   f"{_f(x['clips'])} | {_f(x['ttft_s'])} | {'=' if x['sha256'] == x['source_sha256'] else '≠'} | "
                   f"{_f(x['batch_steps'])} ({_f(x['source_batch_steps'])}) | "
                   f"{_f(x['decode_steps'])} ({_f(x['source_decode_steps'])}) | {x['status']} |")
    if g["cold"]["k_vs_kl"]:
        out += ["", "K − KL cold TTFT: " + ", ".join(f"{c['key']} {c['delta']:+.3f} s" for c in g["cold"]["k_vs_kl"])]
    out += ["", "## Default set and guards", "", f"Default set: {json.dumps(r['default_set'])}", ""]
    if r["guards"]:
        out += ["| Guard | Prime | Phase hashes | C1 tok/s | C1 step ms | 25k tok/s | Xid Δ | MemAvailable after |",
                "|---|---|---|---:|---:|---:|---:|---|"]
        for n, x in r["guards"].items():
            out.append(f"| {n} | {'ok' if x['prime_ok'] else 'DIFF'} | {'ok' if x['hashes_ok'] else 'DIFF'} | "
                       f"{_f(x['c1_tok_s'], 1)} | {_f(x['c1_step_ms'], 2)} | {_f(x['k25_tok_s'], 1)} | {_f(x['xid'])} | "
                       f"{x.get('mem_available_after') or '–'} |")
    out += ["", "## Per boot and step", "",
            "| Boot/step | Class | n | TTFT mean / median / p90 s | Σ TTFT s | Tail mean / median | Turn restores |",
            "|---|---|---:|---|---:|---|---:|"]
    for k, x in r["per_step"].items():
        out += [f"| {k}{' (chain)' if x['chain'] else ''} " + line for line in class_lines(x["classes"])]
    out += ["", "## Boots", "", "| Boot | Arm | Env | Steps | Xid before → after | Fatal |", "|---|---|---|---|---|---:|"]
    for n, b in r["boots"].items():
        m = b["meta"]
        out.append(f"| {n} | {b['arm']} | `{m.get('env', '')}` | {', '.join(b['steps'])} | {m.get('xid_before', '?')} → "
                   f"{m.get('xid_after', '?')} | {m.get('fatal', '–')} |")
    out += ["", "Floor attribution: `<boot>/<step>.prefill-timing.txt` (analysis/prefill_timing.py --min-rows 128 on the "
            "step's engine log).", ""]
    return "\n".join(out)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print(__doc__, file=sys.stderr)
        return 64
    out = Path(argv[0])
    r = collect(out)
    (out / "summary.json").write_text(json.dumps(r, indent=1, default=str))
    (out / "report.md").write_text(format_report(r))
    print(f"verdict: {r['verdict']['verdict']}" + "".join(f"\n  - {x}" for x in r["verdict"]["reasons"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
