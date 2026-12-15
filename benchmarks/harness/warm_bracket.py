#!/usr/bin/env python3
"""Warm bracket mode: one boot, one prime, then every arm flips runtime flags through the engine's
/admin/flags endpoint and runs the decode phases on the same warm server.

Driven by warm_bracket.sh (container lifecycle, safety, watchdog, production restore). Subcommands:

  plan     ARM...                 validate an arm list, write the plan JSON to stdout (human summary on stderr)
  dry-run  --plan F ...           print the session plan with the exact HTTP calls and phase commands
  run      --plan F --out D ...   prime + arm loop against a serving engine (real tools or --backend mock)
  report   --out D                bracket table, JSON summary, cold nsys gate script for the winners
  flip     ARM                    one arm's flips on a serving engine (e.g. a HOLD=1 session): drain, reset, set,
                                  verify; prints {"generation", "changed"}. `flip C` = reset to the boot values.

Arm grammar (one argv token per arm, in run order):
  C | C<n>                        control: POST /admin/flags/reset only (boot-time values). Bare C's are numbered.
  NAME:FLAG=VAL[,FLAG2=VAL2...]   reset, then POST /admin/flags {"set": {...}}; VAL "" unsets the flag. A token
                                  without '=' continues the previous value (WW_UPLOAD_STREAM=attn,route).
  GATE:NAME:FLAG=VAL[,...]        not run warm: emitted into the cold nsys gate script (a profiled boot per arm).
  NAME@P1+P2:FLAG=VAL / C@P1+P2   arm-scoped phases: run only P1, P2 (a subset of PHASES, so their primes exist)
                                  instead of every session phase. For slope-only / solo-only levers: e.g.
                                  `S3@plan1:WW_CONFIDENCE_POLICY_SOLO=cap:3` runs only the one-task planning fixture
                                  (README "Runtime arm vs boot arm").

Endpoint contract (engine side, feature/runtime-flags):
  GET  /admin/flags        -> {"flags": {...}, "switchable": [...], "generation": n}
  POST /admin/flags        {"set": {...}} -> {"applied": {...}, "generation": n, "quiesced": true}; 400 / 409
  POST /admin/flags/reset  -> boot-time values
  /metrics                 runtime_flags_generation, runtime_flags block (optional: step_timing block, see README)
"""
import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "tools"))  # runs under python3 -I
import ww_env  # noqa: E402  (WW_* names)
import app_build  # noqa: E402  (the `app` phase: tools/app_build.py, its log parser and summary)
import ww_measure  # noqa: E402  (timed-window markers read by tools/ww_build.sh)
AGENTS = REPO / "benchmarks" / "results" / "agents"


HIST = AGENTS / "vllm-gap-coding-20261205" / "histories.json"
# 1214 pack (2026-12-14): the 25k reference is session pack-1214's boot I1 prime-25k pass (record mode), checked on
# boot I2; the 1017 file was AGENTS / "e0-e2-20261205" / "C2-c6-25k-c6.jsonl".
REF25 = AGENTS / "session-pack-1214-20261214" / "ref25-1214-I1-prime-25k.jsonl"
GATE_TEMPLATE = AGENTS / "r75-20261207"
# Reference hashes (first 8 hex digits), as benchmarks/results/agents/r73-20261207/check.py:
# six-stream 404k prime replies; coding rows per client (C1 = agent 0).
# 1214 pack (session pack-1214, 2026-12-14: recorded on boot I1 with WW_REF_RECORD=1, identical on boot I2). The prime
# is a receipt-copying task: its six replies are the same text on the 1017 and the 1214 weights. The 1017 coding rows
# were A1 = ["330a1176", "61e41661", "206acbcb", "c9d782ad", "5030dfb0", "185f7089"].
PRIME_REF = ["1aaacc0f", "8f09b580", "5d7f1662", "88a83d2a", "5ce94bd7", "a104425f"]
A1 = ["2aaec29c", "5bf2caa0", "ab034505", "ec7ea5ec", "5c853ab5", "ec8bcaed"]
# Turn-step reference set ("turn1"): production runs WW_PREFIX_TURN_STEPS=1 (session L), which gives every coding prompt
# with an assistant start in its last chunk a new cold schedule, so 5 of the 6 coding rows differ from A1 by design.
# A boot with WW_PREFIX_TURN_STEPS=1 (BOOT_ENV; the harness pins it to 0 otherwise) is checked against A1_TURN1 and
# REF25_TURN1. None = not recorded yet: the session's prime pass becomes the reference (record mode, written to
# session.json "refs"), so a recording session checks its own phases against its prime, not a frozen value.
# Recorded in session M (2026-12-11, white-whale:a4421c3, production flags + WW_PREFIX_TURN_STEPS=1, both coding-prime
# waves identical): agent 0 equals A1, agents 1-5 differ (each of their prompts has a clip, session L section 2).
# 1214 pack: recorded on boot F of session pack-1214 (2026-12-15, white-whale:9a40c5e, both coding-prime waves equal)
# and equal on boot A1 of session pack-1214-inv (white-whale:3e745e5); agents 0 and 2-5 differ from A1. The 1017
# set was ["330a1176", "a11f7946", "8d7f5dee", "1ac08116", "3081156e", "a1b8808e"].
A1_TURN1: list[str] | None = ["5371c7ce", "5bf2caa0", "d966ca31", "fc4f4c6d", "f2bb6152", "95a0849b"]
REF25_TURN1: Path | None = None  # None: the flag-off REF25 holds (session M: 2/2 with turn steps on; single-turn edits)
# The reference set in effect (set per session from the boot flags in Session._run; "flag-off" outside a session).
REFS: dict[str, Any] = dict(set="flag-off", a1=A1, ref25=None, recorded=[])
# Record mode for a new checkpoint or an intended output change (WW_REF_RECORD=1 in the driver's environment; the
# 1214 pack, 2026-12-14): the session's own prime, prime-coding and prime-25k passes and its first needle phase
# become the references (written to session.json "refs" and arms.jsonl) instead of being checked against the frozen
# values above. A second boot without it then checks the frozen values once they are updated from the first.
RECORD_ENV = "WW_REF_RECORD"
# r79: 100k needle probe (tools/needle_hash.py, seed 3901, 32,000 words, 400 tokens): (content, reasoning) hash per depth,
# the r68c output class (r78: the 8 MiB cuBLAS workspace of r76 / r77 changed both; 32 MiB or unset restores them).
# 1214 pack (session pack-1214, 2026-12-14, boots I1 / I2); the 1017 values were
# {0.3: ("e3b0c44298fc", "061524684184"), 0.95: ("4a6fdf5d7a52", "c7a81ed537b4")}.
NEEDLE_REF = {0.3: ("8cc7e58933b4", "435d90451b4e"), 0.95: ("4a6fdf5d7a52", "99aebefcbe6c")}
PRIME_SEED = 26611502719397
PRIME_INPUT = 404000
OUTPUT = 768
# Fatal engine log lines; lib.sh FATAL_RE is the same list for the shell drivers. `engine down:` is the engine's own
# fault line and `step hang:` its step-hang reason (API.md "Health"; code review API pass 4, P1).
FATAL = re.compile(r"error 700|terminating worker|illegal memory|Could not retire|LSE writes|Warp MMU|"
                   r"POISON CHECK FAILED|engine marked unavailable|engine down:|step hang:")
# Process-wide fallbacks that stay on for the rest of the process: every later arm (controls too) would run the
# fallback path, so the bracket is no longer comparable.
STICKY = re.compile(r"hop fusion: disabled for the process|disabled for this process")
RECOVERY = re.compile(r"MoE allocation OOM|recovery=exhausted|scratch recovery|scratch OOM|out of memory", re.I)
# Identity pins on top of production.env (lib.sh HARNESS_PINS, warm_bracket.sh SESSION_ENV, the cold gate's arm
# settings): production injects the terse reasoning style (WW_THINK_STYLE=terse, API.md "Reasoning style"), which
# changes every thinking prompt; pinned to none, controls stay comparable to the stored reference hashes.
IDENTITY_PINS = {"WW_THINK_STYLE": "none"}
FLAG_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")
NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]*$")
CONTROL_RE = re.compile(r"^C\d*$")
SESSION_WIDE = {"WW_STEP_TIMING", "WW_MOE_STATS"}

# Phases (selectable with PHASES=): long_decode 404k coding C6 / C1, edit_scaling 25k C6.
PHASES = {
    # "pre": a C6 warm-up pass right after the flip (first-use costs of the arm's variants: lazy module load,
    # smem opt-in, first-use buffers), summarized and hash-checked like c6 but never used for verdicts.
    "pre": dict(tool="long_decode", clients=6, rounds=1),
    "c6": dict(tool="long_decode", clients=6, rounds=2),
    "c1": dict(tool="long_decode", clients=1, rounds=2),
    "25k": dict(tool="edit_scaling", clients=6, waves=2, vary=7),
    # "needle": the 100k needle probe (two ~101k prompts, 400 tokens each), identity only (hashes vs NEEDLE_REF), no
    # verdict metric. Prompt-path output-class check: the first computation of a session is cold; later arms (and
    # sessions on a warm tier) restore the stored prompts almost entirely (r79: 202,368 of 202,383 tokens reused).
    "needle": dict(tool="needle_hash", clients=1),
    # "app": the app-building agent fixture (tools/app_build.py, C1, five multi-turn tasks with thinking and canned tool
    # results, v2 defaults: ~40k-token frozen history, 8,192 tokens per request, 0.5 s tool delay); identity vs the
    # session's prime-app pass, verdict metric app tok/s (docs: harness README, "App phase").
    "app": dict(tool="app_build", clients=1, args=[]),
    # "app-short": the pre-v2 quick settings (no history, 1,024 tokens, 2 requests per turn, no tool delay), a
    # regression guard; identity vs prime-app-short, no verdict metric.
    "app-short": dict(tool="app_build", clients=1, args=app_build.SHORT_ARGS),
    # "plan1": the shortest identity fixture, ONE planning task of the app fixture (C1, greedy, v2 defaults); identity
    # vs the session's prime-plan1 pass, verdict metric plan1 tok/s. For solo / slope-only runtime arms (README,
    # "Runtime arm vs boot arm").
    "plan1": dict(tool="app_build", clients=1, args=["--tasks", app_build.PLANNING_IDS[0]]),
}
APP_PHASES = ("app", "app-short", "plan1")
# App-fixture phases whose hash difference invalidates the arm (plan1 is the identity fixture of runtime arms); a
# difference in the other app phases fails only that phase.
STRICT_APP_PHASES = ("plan1",)
# Phases whose client run is a timed window (ww_measure, tools/ww_build.sh freezes builds meanwhile): every arm phase
# with a speed metric. Not the prime steps, the `pre` warm-up pass (no verdict) or the identity-only `needle` phase:
# builds may run there.
UNTIMED_PHASES = ("pre", "needle")
# Prime steps: the six-stream prime (reference hashes), then one pass of every workload the phases use, so
# that every arm (also the first) starts its phases from restored prefixes instead of one cold arm.
PRIME_STEPS = {
    "prime": dict(tool="six_streams"),
    "prime-coding": dict(tool="long_decode", clients=6, rounds=1),
    "prime-25k": dict(tool="edit_scaling", clients=6, waves=2, vary=7),
    "prime-app": dict(tool="app_build", clients=1, args=[]),
    "prime-app-short": dict(tool="app_build", clients=1, args=app_build.SHORT_ARGS),
    "prime-plan1": dict(tool="app_build", clients=1, args=["--tasks", app_build.PLANNING_IDS[0]]),
}
# Rough durations (s) from the r73/r75 cold-boot sessions, for the dry-run estimate only.
EST = {"boot": 80, "prime": {"cold": 210, "warm": 30}, "prime-coding": {"cold": 230, "warm": 30},
       "prime-25k": {"cold": 60, "warm": 50}, "pre": 30, "c6": 40, "c1": 12, "25k": 45, "needle": 25, "flip": 20,
       # app (v2 defaults): session B (reports/app-baseline-20261209.md) measured 3 tasks (threejs, fastapi, rust)
       # at 274 s first pass / 238 s repeat (~80-90 s per task); x 5 tasks, rounded up; app-short: pre-v2
       "prime-app": {"cold": 470, "warm": 410}, "app": 410,
       "prime-app-short": {"cold": 150, "warm": 120}, "app-short": 120,
       # plan1: one planning task at the v2 defaults (~one fifth of the app phase, planning turns run longer)
       "prime-plan1": {"cold": 130, "warm": 110}, "plan1": 110}


class PlanError(ValueError):
    pass


class ArmError(RuntimeError):
    """The arm could not be set up or verified (engine state unexpected): stop the session."""


class Fault(RuntimeError):
    """GPU / engine fault (Xid change, fatal log line, hang, container gone): stop, save, restore."""


# ----------------------------------------------------------------------------------------------- plan
def split_scope(head):
    """`NAME@P1+P2` -> (NAME, [P1, P2]); `NAME` -> (NAME, None)."""
    name, at, scope = head.partition("@")
    if not at:
        return name, None
    ph = [p for p in scope.split("+") if p]
    if not ph or len(ph) != len(scope.split("+")):
        raise PlanError(f"{head!r}: expected NAME@PHASE[+PHASE...]")
    bad = [p for p in ph if p not in PHASES]
    if bad:
        raise PlanError(f"{head!r}: unknown phase(s) {', '.join(bad)} (known: {', '.join(PHASES)})")
    if len(set(ph)) != len(ph):
        raise PlanError(f"{head!r}: a phase given twice")
    return name, ph


def parse_arm(spec):
    spec = spec.strip()
    gate = spec.startswith("GATE:")
    if gate:
        spec = spec[5:]
    head = spec.partition(":")[0]
    cname, cphases = split_scope(head) if CONTROL_RE.match(head.partition("@")[0]) else (None, None)
    if cname is not None and spec == head:
        if gate:
            raise PlanError("GATE:C is implicit: the gate script always brackets the gate arms with controls")
        return dict(name=cname, control=True, gate=False, set={}, phases=cphases)
    name, sep, rest = spec.partition(":")
    name, phases = split_scope(name)
    if phases is not None and gate:
        raise PlanError(f"{spec!r}: a GATE arm runs a cold profiled boot, not phases (drop the @scope)")
    if not sep:
        raise PlanError(f"{spec!r}: expected C, NAME:FLAG=VAL[,FLAG=VAL...] or GATE:NAME:FLAG=VAL[,...]")
    if not NAME_RE.match(name) or CONTROL_RE.match(name):
        raise PlanError(f"{spec!r}: bad arm name {name!r} (letters, digits, _ . -; C<n> is reserved for controls)")
    flags, last = {}, None
    for tok in rest.split(","):
        if "=" in tok:
            k, v = tok.split("=", 1)
            if not FLAG_RE.match(k):
                raise PlanError(f"{spec!r}: bad flag name {k!r}")
            if k.startswith(ww_env.RETIRED_PREFIX):  # retired 2026-12-15 (docs/names.md): the engine ignores it
                raise PlanError(f"{spec!r}: {k} uses the retired {ww_env.RETIRED_PREFIX} prefix "
                                f"(use {ww_env.PREFIX}{k[len(ww_env.RETIRED_PREFIX):]})")
            if k in flags:
                raise PlanError(f"{spec!r}: {k} given twice")
            flags[k], last = v, k
        elif not tok:
            raise PlanError(f"{spec!r}: empty token")
        elif last is None:
            raise PlanError(f"{spec!r}: {tok!r} has no FLAG= before it")
        else:
            flags[last] += "," + tok
    if not flags:
        raise PlanError(f"{spec!r}: an arm needs at least one flag (use C for a control)")
    return dict(name=name, control=False, gate=gate, set=flags, phases=phases)


def parse_plan(specs, phases="c6,c1,25k") -> dict[str, Any]:
    arms, n = [], 0
    for s in specs:
        for part in (s.split() if " " in s.strip() else [s]):
            arms.append(parse_arm(part))
    if not arms:
        raise PlanError("empty arm list")
    used = {a["name"] for a in arms if a["name"] != "C"}
    for a in arms:
        if a["name"] == "C":
            n += 1
            while f"C{n}" in used:
                n += 1
            a["name"] = f"C{n}"
            used.add(a["name"])
    names = [a["name"] for a in arms]
    dup = sorted({x for x in names if names.count(x) > 1})
    if dup:
        raise PlanError(f"duplicate arm names: {', '.join(dup)}")
    ph = [p for p in phases.split(",") if p]
    bad = [p for p in ph if p not in PHASES]
    if bad or not ph:
        raise PlanError(f"PHASES must be a comma list of {', '.join(PHASES)} (got {phases!r})")
    warm = [a for a in arms if not a["gate"]]
    warnings = []
    for a in warm:
        extra = [p for p in (a.get("phases") or []) if p not in ph]
        if extra:
            raise PlanError(f"{a['name']}: arm phase(s) {', '.join(extra)} not in PHASES ({','.join(ph)}); the session "
                            "primes only its PHASES, so add them there")
    if warm and not any(a["control"] for a in warm):
        raise PlanError("a warm bracket needs at least one control (C)")
    for a in warm:
        p, nx = neighbours(warm, a["name"])
        if not a["control"] and (p is None or nx is None):
            warnings.append(f"{a['name']}: no control on {'both sides' if p is None and nx is None else 'one side'}"
                            " -> verdict 'no-bracket' (recommended order C / X1 / X2 / C / X3 / X4 / C)")
        if not a["control"] and p is not None and nx is not None:
            mine = set(a.get("phases") or ph)
            for c in (p, nx):
                theirs = set(next(x for x in warm if x["name"] == c).get("phases") or ph)
                if not mine <= theirs:
                    warnings.append(f"{a['name']}: control {c} does not run {', '.join(sorted(mine - theirs))}; those "
                                    "metrics get no verdict")
        for k, v in a["set"].items():
            if k in IDENTITY_PINS and v != IDENTITY_PINS[k]:
                warnings.append(f"{a['name']}: {k}={v} changes the rendered prompts, so its greedy hashes differ from the"
                                " references by design (identity marks the arm invalid; compare tok/s and the app's"
                                " ~style hashes instead)")
            if k in SESSION_WIDE:
                warnings.append(f"{a['name']}: {k} is session-wide (boot env); flipping it mid-session skews the windows")
    for a in arms:
        if a["gate"] and any(v == "" for v in a["set"].values()):
            warnings.append(f"{a['name']}: the cold gate cannot unset a flag (override.yml uses ${{VAR:-default}}, so an"
                            " empty value boots the production value); the arm is left out of gate_cmds.sh")
    if warm and not warm[0]["control"]:
        warnings.append("the first warm arm is not a control: it also absorbs any first-arm-after-prime effect")
    return dict(arms=arms, phases=ph, warnings=warnings)


def neighbours(warm, name):
    """Nearest control before and after the named arm in the warm sequence (None when absent)."""
    idx = [a["name"] for a in warm].index(name)
    prev = next((a["name"] for a in reversed(warm[:idx]) if a["control"]), None)
    nxt = next((a["name"] for a in warm[idx + 1:] if a["control"]), None)
    return prev, nxt


def expected_flags(boot, arm):
    exp = dict(boot)
    for k, v in arm["set"].items():
        if v == "":
            exp.pop(k, None)
        else:
            exp[k] = v
    return {k: v for k, v in exp.items() if v != ""}


def flag_mismatches(expected, effective, keys=None):
    """Differences between expected and effective flags; '' and absent are the same (unset)."""
    eff = {k: v for k, v in (effective or {}).items() if v not in ("", None)}
    keys = set(expected) | set(eff) if keys is None else set(keys)
    return {k: (expected.get(k, ""), eff.get(k, "")) for k in sorted(keys) if expected.get(k, "") != eff.get(k, "")}


# ------------------------------------------------------------------------------------------ http
class Engine:
    def __init__(self, base, key, timeout=30):
        self.base, self.key, self.timeout = base.rstrip("/"), key, timeout

    def req(self, method, path, body=None) -> tuple[int, dict[str, Any]]:
        data = None if body is None else json.dumps(body).encode()
        r = urllib.request.Request(self.base + path, data=data, method=method,
                                   headers={**ww_env.auth_headers(self.key), "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(r, timeout=self.timeout) as resp:
                raw = resp.read()
                return resp.status, (json.loads(raw) if raw.strip() else {})
        except urllib.error.HTTPError as e:
            raw = e.read().decode(errors="replace")
            try:
                return e.code, json.loads(raw)
            except ValueError:
                return e.code, {"error": raw[:500]}

    def metrics(self) -> dict[str, Any]:
        st, m = self.req("GET", "/metrics")
        if st != 200:
            raise ArmError(f"/metrics returned {st}: {m}")
        return m

    def flags(self) -> dict[str, Any]:
        st, f = self.req("GET", "/admin/flags")
        if st != 200 or "flags" not in f:
            raise ArmError(f"GET /admin/flags returned {st}: {f} (the image needs the feature/runtime-flags endpoint, and WW_ADMIN_FLAGS must not be 0)")
        return f


def idle(m):
    return not any(m.get(k) for k in ("logical_active", "active", "prefilling", "decoding"))


def drain(engine, timeout=180, poll=0.5, need=2):
    """Wait until no session is active, prefilling or decoding for `need` consecutive polls."""
    deadline, ok = time.monotonic() + timeout, 0
    while time.monotonic() < deadline:
        ok = ok + 1 if idle(engine.metrics()) else 0
        if ok >= need:
            return
        time.sleep(poll)
    raise ArmError(f"engine did not drain within {timeout} s")


def post_flags(engine, path, body, retries=6, drain_fn=None) -> dict[str, Any]:
    """POST with 409 handling (drain, retry). 400 = rejected, nothing applied."""
    for attempt in range(retries):
        st, r = engine.req("POST", path, body)
        if st == 409:
            (drain_fn or (lambda: time.sleep(1)))()
            time.sleep(0.5 * (attempt + 1))
            continue
        if st == 400:
            raise ArmError(f"POST {path} {json.dumps(body)} rejected (400, nothing applied): {r}")
        if st != 200:
            raise ArmError(f"POST {path} returned {st}: {r}")
        if r.get("quiesced") is not True:
            raise ArmError(f"POST {path}: quiesced={r.get('quiesced')!r} (expected true)")
        r["retries_409"] = attempt
        return r
    raise ArmError(f"POST {path}: still 409 after {retries} drains")


def apply_arm(engine, arm, boot_flags, drain_fn=None, settle_s=30) -> dict[str, Any]:
    """Reset to boot values, apply the arm's set, verify the effective values. Returns the record."""
    t = time.time()
    rr = post_flags(engine, "/admin/flags/reset", {}, drain_fn=drain_fn)
    sr = post_flags(engine, "/admin/flags", {"set": arm["set"]}, drain_fn=drain_fn) if arm["set"] else None
    want_gen = (sr or rr).get("generation")
    deadline = time.monotonic() + settle_s
    while True:
        g = engine.flags()
        if want_gen is None or g.get("generation") is None or g["generation"] >= want_gen:
            break
        if time.monotonic() > deadline:
            raise ArmError(f"generation {g.get('generation')} never reached {want_gen}")
        time.sleep(0.2)
    exp = expected_flags(boot_flags, arm)
    mism = flag_mismatches(exp, g["flags"])
    if mism:
        raise ArmError(f"{arm['name']}: effective flags differ from the plan: "
                       + ", ".join(f"{k} want {a!r} got {b!r}" for k, (a, b) in mism.items()))
    return dict(reset=rr, set=sr, generation=g.get("generation"), effective=g["flags"], t=t)


def flip(engine, spec, drain_fn=None) -> dict[str, Any]:
    """One arm (same grammar as the bracket: C, NAME:FLAG=VAL[,...]; an @scope is ignored) on a serving engine, for
    manual work on a held session (warm_bracket.sh HOLD=1): drain, reset to the boot values, set, verify."""
    arm = parse_arm(spec)
    if arm["gate"]:
        raise PlanError("a GATE arm needs a cold profiled boot; it cannot be flipped on a serving engine")
    drain_fn = drain_fn or (lambda: drain(engine))
    drain_fn()
    post_flags(engine, "/admin/flags/reset", {}, drain_fn=drain_fn)
    boot = {k: v for k, v in engine.flags()["flags"].items() if v not in ("", None)}
    sw = set(engine.flags().get("switchable") or [])
    bad = sorted(set(arm["set"]) - sw)
    if bad:
        raise ArmError(f"not switchable at runtime (boot-only): {', '.join(bad)}")
    r = apply_arm(engine, arm, boot, drain_fn=drain_fn)
    return dict(arm=arm["name"], generation=r["generation"],
                changed={k: v for k, v in r["effective"].items() if boot.get(k) != v and v not in ("", None)},
                unset=sorted(k for k, v in arm["set"].items() if v == ""))


# --------------------------------------------------------------------------------------- metrics
GAUGE = re.compile(r"(^|\.)(peak_\w*|max_\w*|enabled|mode|path|spec_k|spec_k_solo|logical_active|active|resident|"
                   r"waiting|swapped|prefilling|decoding|processed_tokens|\w*high_water|\w*limit_bytes|ram_bytes|"
                   r"disk_bytes|arena_v2_bytes|arena_bytes|shard_bytes|link_bytes|runtime_flags_generation|"
                   r"generation)(\.\d+)?$")


def flatten(d, prefix=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flatten(v, f"{prefix}{k}."))
    elif isinstance(d, list):
        for i, v in enumerate(d):
            out.update(flatten(v, f"{prefix}{i}."))
    else:
        out[prefix[:-1]] = d
    return out


def num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def metrics_delta(before, after):
    """Counter deltas after - before over the flattened /metrics; gauges (peaks, sizes, state) are skipped."""
    fa, fb = flatten(before or {}), flatten(after or {})
    out = {}
    for k, v in fb.items():
        if not num(v) or GAUGE.search(k) or k.startswith("runtime_flags."):
            continue
        a = fa.get(k, 0)
        d = v - (a if num(a) else 0)
        out[k] = round(d, 6) if isinstance(d, float) else d
    return out


def ts_epoch(s):
    """Docker/RFC3339 timestamp (nanoseconds allowed) -> epoch seconds."""
    s = s.rstrip("Z")
    if "." in s:
        a, b = s.split(".", 1)
        tz = re.search(r"[+-]\d\d:\d\d$", b)
        frac = b[:tz.start()] if tz else b
        s = f"{a}.{frac[:6]}" + (tz.group(0) if tz else "")
    dt = datetime.fromisoformat(s)
    return (dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).timestamp()


STEP_LINE = re.compile(r"^(\S+)\s.*step-timing (.*)$")


def step_timing(log, t0, t1):
    """Mean of the step-timing lines (256 multi-session steps each) emitted inside [t0, t1]."""
    rows = []
    for line in log.splitlines():
        m = STEP_LINE.match(line)
        if not m:
            continue
        try:
            t = ts_epoch(m.group(1))
        except ValueError:
            continue
        if t0 <= t <= t1:
            rows.append({k: float(v) for k, v in re.findall(r"(\w+)=([\d.]+)", m.group(2))})
    if not rows:
        return None
    keys = ("sessions", "base_rows", "draft_width", "draft_ms", "forward_ms", "finish_ms")
    return {k: round(mean(r.get(k, 0) for r in rows), 3) for k in keys} | {"n": len(rows), "source": "log"}


def step_timing_metrics(delta):
    """Exact per-phase step timing from cumulative /metrics step_timing counters, when the engine exports them."""
    steps = delta.get("step_timing.steps")
    if not steps:
        return None
    out = {"n_steps": steps, "source": "metrics"}
    for k, src in (("forward_ms", "forward_ms_sum"), ("draft_ms", "draft_ms_sum"), ("finish_ms", "finish_ms_sum"),
                   ("sessions", "sessions_sum"), ("base_rows", "rows_sum"), ("draft_width", "draft_tokens_sum")):
        v = delta.get(f"step_timing.{src}")
        if v is not None:
            out[k] = round(v / steps, 3)
    return out


def jsonl(path):
    p = Path(path)
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        if line.strip().startswith("{"):
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def ref25():
    if REFS.get("ref25") is not None:  # turn1 set: recorded 25k waves of this session, or REF25_TURN1
        return REFS["ref25"]
    return {r["wave"]: r for r in jsonl(REF25)}


def select_refs(boot_flags):
    """Pick the reference set from the boot flags: WW_PREFIX_TURN_STEPS on -> turn1 (A1_TURN1, REF25_TURN1; None =
    record mode), else flag-off (A1, REF25). Runtime arms that flip WW_PREFIX_TURN_STEPS are not covered."""
    turn = str(boot_flags.get("WW_PREFIX_TURN_STEPS", "0")) not in ("", "0")
    if not turn:
        REFS.update(set="flag-off", a1=A1, ref25=None, recorded=[])
    else:
        REFS.update(set="turn1", a1=A1_TURN1, recorded=[],
                    ref25=({r["wave"]: r for r in jsonl(REF25_TURN1)} if REF25_TURN1 else None))
    record = os.environ.get(RECORD_ENV) == "1"
    REFS.update(record=record, prime=None, needle=None)
    if record:
        REFS.update(a1=None, ref25=None)
    return REFS["set"]


def sig25(r):
    return [(x.get("content_sha256"), x.get("reasoning_sha256")) for x in r.get("rows", [])]


def coding_hashes(records, clients):
    waves = [r for r in records if "rows" in r and "aggregate_decode_tok_s" in r]
    ref = REFS["a1"] or A1
    bad = [(r["wave"], i, x["sha256"][:8]) for r in waves for i, x in enumerate(r["rows"]) if x["sha256"][:8] != ref[i]]
    total = clients * len(waves)
    return dict(ok=bool(waves) and not bad and all(len(r["rows"]) == clients for r in waves),
                good=total - len(bad), total=total, first_diff=list(bad[0]) if bad else None,
                rows=[[x["sha256"] for x in r["rows"]] for r in waves])


def needle_hashes(records):
    rows = [r for r in records if "depth" in r]
    if REFS.get("record") and REFS.get("needle") is None and {r["depth"] for r in rows} == set(NEEDLE_REF):
        # record mode: the session's first needle phase is the reference for its later ones
        REFS["needle"] = {r["depth"]: (r.get("content_sha"), r.get("reasoning_sha")) for r in rows}
        REFS["recorded"].append("needle")
    ref = REFS.get("needle") or NEEDLE_REF
    bad = [r["depth"] for r in rows if ref.get(r["depth"]) != (r.get("content_sha"), r.get("reasoning_sha"))]
    return dict(ok={r["depth"] for r in rows} == set(ref) and not bad, good=len(rows) - len(bad),
                total=len(ref), first_diff=bad[0] if bad else None, recorded=bool(REFS.get("needle")),
                rows=[[r["depth"], r.get("content_sha"), r.get("reasoning_sha")] for r in rows])


def phase_summary(phase, records, delta, log, t0, t1, vram_min=None, ref=None):
    """Per-phase numbers for one arm. delta = metrics_delta over the phase window."""
    out: dict[str, Any] = dict(phase=phase, seconds=round(t1 - t0, 1), batch_steps=delta.get("batch_steps"),
               fills=delta.get("decode_arena.decode_expert_fills"), vram_min=vram_min)
    st = step_timing_metrics(delta) or step_timing(log, t0, t1)
    out["step_timing"] = st
    if phase in APP_PHASES:
        out.update(app_phase(records, log, ref, delta))
        out["counters"] = {k: v for k, v in delta.items()
                           if k.startswith(("prefix_reused", "requests_started", "batch_steps", "gate_min_chain.",
                                            "draft_skip."))}
        return out
    if phase == "needle":
        out["hashes"] = needle_hashes(records)
        out["counters"] = {k: v for k, v in delta.items() if k.startswith(("prefix_reused", "requests_started"))}
        return out
    if phase in ("c6", "c1", "pre"):
        spec = PHASES[phase]
        waves = [r for r in records if "aggregate_decode_tok_s" in r]
        meas = [r for r in waves if not r.get("warmup")]
        out["hashes"] = coding_hashes(records, spec["clients"])
        if meas:
            out["median_up_tok_s"] = round(median(r["aggregate_decode_tok_s"] for r in meas), 1)
            out["waves_up"] = [round(r["aggregate_decode_tok_s"], 1) for r in waves]
        bs = delta.get("batch_steps")
        if bs and waves and meas:
            spw = bs / len(waves)
            out["steps_per_wave"] = round(spw, 1)
            out["tokens_per_step"] = round(spec["clients"] * OUTPUT / spw, 2)
            out["step_ms"] = round(mean(r["decode_span_s"] for r in meas) / spw * 1000, 2)
        if st:
            out["forward_ms"] = st.get("forward_ms")
            out["rows_per_step"] = st.get("base_rows")
    else:
        waves = [r for r in records if "shared_tok_s" in r]
        meas = [r for r in waves if not r.get("warmup")]
        if meas:
            out["tok_s"] = round(mean(r["shared_tok_s"] for r in meas), 1)
            out["waves_tok_s"] = [round(r["shared_tok_s"], 1) for r in waves]
        ref = ref25() if ref is None else ref
        good = sum(1 for r in waves if r["wave"] in ref and sig25(r) == sig25(ref[r["wave"]]))
        out["hashes"] = dict(ok=bool(waves) and good == len(waves), good=good, total=len(waves),
                             rows=[sig25(r) for r in waves], reference=(str(REF25) if REFS["ref25"] is None else f"{REFS['set']} set") if ref else None)
        if st:
            out["forward_ms"] = st.get("forward_ms")
            out["rows_per_step"] = st.get("base_rows")
        bs = delta.get("batch_steps")
        if bs:
            toks = sum((x.get("usage") or {}).get("completion_tokens", 0) for r in waves for x in r.get("rows", []))
            if toks:
                out["tokens_per_step"] = round(toks / bs, 2)
    keep = ("decode_arena", "decode_arena_v2", "hop_fusion", "upload_stream", "split_argmax", "meminfo_cache",
            "spec_k_", "multi_", "six_target", "prefix_reused", "requests_started", "batch_steps", "rotations",
            "resumes", "prompt_buffer_release", "decode_moe", "cp_index", "step_timing", "fast_attn_",
            "gate_min_chain.", "draft_skip.")
    out["counters"] = {k: v for k, v in delta.items() if k.startswith(keep)}
    return out


def app_hashes(records, ref):
    """Per-task output hashes of an app phase against the reference {task: sha256} (the session's prime-app pass)."""
    tasks = [r for r in records if "task" in r and "sha256" in r]
    names = [app_build.job_name(r) for r in tasks]
    bad = [n for n, r in zip(names, tasks) if ref is not None and ref.get(n) != r["sha256"]]
    missing = sorted(set(ref or {}) - set(names))
    return dict(ok=bool(tasks) and not bad and not missing, good=len(tasks) - len(bad), total=len(ref or names),
                first_diff=(bad or missing or [None])[0], rows={n: r["sha256"] for n, r in zip(names, tasks)},
                reference="prime-app" if ref is not None else None)


def app_phase(records, log, ref, delta=None):
    """App phase numbers: decode tok/s, thinking share, tokens per batch step (/metrics), accepted and proposed per
    drafted step (engine log `speculative` lines, attributed per task window), output identity; with a
    WW_SPEC_PROBE=1 boot also the probe counters and rates (phase: the /metrics delta; per task: app_build's own)."""
    tasks = [r for r in records if "task" in r and "sha256" in r]
    spec = app_build.attribute(tasks, log or "")
    s = app_build.summary(tasks, 1, spec) if tasks else {}
    acc, prop = app_build.per_step(spec)
    probe = app_build.probe_from_flat(delta) or app_build.probe_add(r.get("probe") for r in tasks)
    extra: dict[str, Any] = {}
    if probe is not None:
        extra = dict(probe=probe, probe_rates=app_build.probe_rates(probe),
                     probe_tasks={app_build.job_name(r): r.get("probe_rates") for r in tasks if r.get("probe")})
    # WW_TREE_LOWCONF (runtime flag): the phase's /metrics delta, else the tasks' own deltas.
    tree = app_build.tree_from_flat(delta) or app_build.tree_add(r.get("tree") for r in tasks)
    if tree is not None and app_build.tree_rates(tree):
        extra.update(tree=tree, tree_rates=app_build.tree_rates(tree, s.get("output_tokens")),
                     tree_tasks={app_build.job_name(r): r.get("tree_rates") for r in tasks if r.get("tree_rates")})
    return dict(**extra, hashes=app_hashes(tasks, ref), tok_s=s.get("decode_tok_s"), output_tokens=s.get("output_tokens"),
                thinking_share=s.get("thinking_share"), tokens_per_step=s.get("tokens_per_step"),
                accepted_per_step=acc, proposed_per_step=prop, spec=spec,
                tasks={app_build.job_name(r): dict(tok_s=r.get("decode_tok_s"), tokens=r.get("output_tokens"),
                                                   thinking_share=r.get("thinking_share"),
                                                   accepted_per_step=r.get("accepted_per_step"),
                                                   proposed_per_step=r.get("proposed_per_step")) for r in tasks})


def probe_line(name, x):
    """One `spec probe` report line from app_build.probe_rates (None -> nothing)."""
    if not x:
        return None
    pct = lambda v: "-" if v is None else f"{100 * v:.1f}%"  # noqa: E731
    num_ = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
    gain = " / ".join(f"{pct(v)} @{ms} ms" for ms, v in (x.get("tree2_gain") or {}).items())
    return (f"  {name}: gated {x.get('gated')}/{x.get('steps')} solo steps ({pct(x.get('gated_step_share'))}), "
            f"{pct(x.get('gated_time_share'))} of decode time; p={num_(x.get('p'))} q={num_(x.get('q'))} "
            f"top4={num_(x.get('top4'))}; gated step {x.get('gated_step_ms')} ms (probe {x.get('probe_ms_per_gated')} ms)"
            + (f"; tree (2) phase gain {gain}{' GO' if x.get('go') else ''}" if gain else ""))


def probe_lines(arm):
    """Report lines of an arm's app phase under WW_SPEC_PROBE=1 (overall, then per task); [] without the probe."""
    app = (arm.get("phases") or {}).get("app") or {}
    if not app.get("probe_rates"):
        return []
    out = [f"spec probe {arm['name']} (p = top1/gated, q = runner-up/(gated - top1); go at >= "
           f"+{100 * app_build.GO_GAIN:.0f}% modelled phase gain):"]
    rows = [probe_line("all", app["probe_rates"])]
    rows += [probe_line(n, r) for n, r in (app.get("probe_tasks") or {}).items()]
    return out + [x for x in rows if x]


def tree_line(name, x):
    """One `spec tree` report line from app_build.tree_rates (None -> nothing)."""
    if not x:
        return None
    pct = lambda v: "-" if v is None else f"{100 * v:.1f}%"  # noqa: E731
    num_ = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
    return (f"  {name}: fired {x.get('fired')}/{x.get('gated')} gated rounds ({pct(x.get('fired_share'))}; skipped "
            f"parity {x.get('skipped_parity')} other {x.get('skipped_other')}); root hit c1={pct(x.get('c1'))} "
            f"c2={pct(x.get('c2'))} later={pct(x.get('later'))} child={pct(x.get('child'))}; "
            f"+{num_(x.get('extra_per_fired'))} tokens and {num_(x.get('rows_per_fired'))} rows per tree round "
            f"({pct(x.get('extra_share'))} of the output), drafting {num_(x.get('draft_ms_per_fired'))} ms")


def tree_lines(arm):
    """Report lines of an arm's app phase with WW_TREE_LOWCONF counters (overall, then per task); [] without."""
    app = (arm.get("phases") or {}).get("app") or {}
    if not app.get("tree_rates"):
        return []
    rows = [tree_line("all", app["tree_rates"])]
    rows += [tree_line(n, r) for n, r in (app.get("tree_tasks") or {}).items()]
    return [f"spec tree {arm['name']} (WW_TREE_LOWCONF rounds on gated solo steps; identity column = app hashes):"] + \
        [x for x in rows if x]


def fault_scan(log):
    fatal = [l for l in log.splitlines() if FATAL.search(l)]
    rec = [l for l in log.splitlines() if RECOVERY.search(l)]
    return fatal, rec


def arm_metrics(arm_rec):
    """The three bracket metrics (+ aux) of one arm record."""
    ph = arm_rec.get("phases", {})
    c1, c6, k25, app = ph.get("c1", {}), ph.get("c6", {}), ph.get("25k", {}), ph.get("app", {})
    c6fwd = c6.get("forward_ms")
    clean = (c6.get("step_timing") or {}).get("source") == "metrics"
    return {"c1_step_ms": c1.get("step_ms"),
            "c6_forward_ms": c6fwd,
            "c6_forward_src": (c6.get("step_timing") or {}).get("source"),
            "c6_step_ms": c6.get("step_ms"),
            "k25_tok_s": k25.get("tok_s"),
            "c1_tokens_per_step": c1.get("tokens_per_step"),
            "c6_rows_per_step": c6.get("rows_per_step"),
            "app_tok_s": None if arm_rec.get("app_hashes_ok") is False else app.get("tok_s"),
            "app_failed": arm_rec.get("app_hashes_ok") is False,
            "app_accepted_per_step": app.get("accepted_per_step"),
            "app_thinking_share": app.get("thinking_share"),
            "app_short_tok_s": ph.get("app-short", {}).get("tok_s"),
            "plan1_tok_s": None if (ph.get("plan1", {}).get("hashes") or {}).get("ok") is False
            else ph.get("plan1", {}).get("tok_s"),
            "fills": {p: v.get("fills") for p, v in ph.items()},
            "clean_forward": clean}


# Bracket metrics: (key, lower is better). C6 forward ms comes from step-timing; when it is only available from
# log lines (windows of 256 steps that can straddle arms), the verdict uses C6 step ms (client spans / batch steps).
VERDICT_METRICS = [("c1_step_ms", True), ("c6_ms", True), ("k25_tok_s", False), ("app_tok_s", False),
                   ("plan1_tok_s", False)]


def verdict_value(m, key):
    if key == "c6_ms":
        return m["c6_forward_ms"] if m.get("clean_forward") else m.get("c6_step_ms")
    return m.get(key)


def bracket(arms):
    """arms: ordered warm arm records (name, control, ok, metrics). Returns {name: verdict dict}."""
    by = {a["name"]: a for a in arms}
    warm = [dict(name=a["name"], control=a["control"]) for a in arms]
    out = {}
    for a in arms:
        if a["control"]:
            continue
        p, n = neighbours(warm, a["name"])
        v: dict[str, Any] = dict(prev=p, next=n, metrics={})
        if not a.get("ok", False):
            v["verdict"] = "invalid"
            out[a["name"]] = v
            continue
        if p is None or n is None:
            v["verdict"] = "no-bracket"
            out[a["name"]] = v
            continue
        beats = worse = 0
        for key, lower in VERDICT_METRICS:
            x = verdict_value(a["metrics"], key)
            cs = [verdict_value(by[c]["metrics"], key) for c in (p, n)]
            if x is None or None in cs:
                v["metrics"][key] = None
                continue
            b = all((x < c) if lower else (x > c) for c in cs)
            w = all((x > c) if lower else (x < c) for c in cs)
            ref = mean(cs)
            v["metrics"][key] = dict(arm=x, controls=cs, delta_pct=round((x - ref) / ref * 100, 2) if ref else None,
                                     beats_both=b, worse_than_both=w)
            beats += b
            worse += w
        v["beats_both"] = beats > 0 and worse == 0
        v["verdict"] = ("beats both neighbouring controls" if v["beats_both"] else
                        "mixed" if beats and worse else "worse than both" if worse else "not better than both")
        out[a["name"]] = v
    return out


def control_spread(arms):
    out = {}
    cs = [a for a in arms if a["control"] and a.get("ok")]
    for key, _ in VERDICT_METRICS:
        xs = [verdict_value(a["metrics"], key) for a in cs]
        xs = [x for x in xs if x is not None]
        if len(xs) >= 2:
            out[key] = dict(min=min(xs), max=max(xs), spread_pct=round((max(xs) - min(xs)) / mean(xs) * 100, 2))
    return out


# --------------------------------------------------------------------------------------- backends
class DockerBackend:
    service = "white-whale-bench"  # harness container (override.yml container_name)

    def logs_cmd(self, since):
        # Epoch seconds: docker reads a zone-less ISO timestamp as LOCAL time, which on a UTC-8 host pointed 8 h into
        # the future and returned no lines at all (fatal-line and step-timing scans silently empty).
        return ["docker", "logs", "-t", "--since", f"{max(since - 2, 0):.3f}", self.service]

    def logs_since(self, since):
        r = subprocess.run(self.logs_cmd(since), capture_output=True, text=True)
        return r.stdout + r.stderr

    def running(self):
        r = subprocess.run(["docker", "ps", "-q", "-f", f"name=^{self.service}$"], capture_output=True, text=True)
        return bool(r.stdout.strip())

    def xid_count(self):
        r = subprocess.run(["journalctl", "-k", "-b", "--no-pager"], capture_output=True, text=True)
        return sum(1 for l in r.stdout.splitlines() if "xid" in l.lower())

    def vram(self):
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits",
                            "-i", ww_env.get("WW_GPUS", "1,2")], capture_output=True, text=True)
        return {a.strip(): int(b) for a, b in (l.split(",") for l in r.stdout.splitlines() if "," in l)}


class MockBackend:
    def __init__(self, log_path, xid_path, engine):
        self.log_path, self.xid_path, self.engine = Path(log_path), Path(xid_path), engine

    def logs_since(self, since):
        if not self.log_path.exists():
            return ""
        keep = []
        for l in self.log_path.read_text().splitlines():
            try:
                if ts_epoch(l.split()[0]) >= since - 2:
                    keep.append(l)
            except (ValueError, IndexError):
                pass
        return "\n".join(keep)

    def running(self):
        try:
            return self.engine.req("GET", "/health")[0] == 200
        except OSError:
            return False

    def xid_count(self):
        return int(self.xid_path.read_text().strip() or 0) if self.xid_path.exists() else 0

    def vram(self):
        return {"1": 2048, "2": 2304}


class VramSampler(threading.Thread):
    def __init__(self, backend, every=2.0):
        super().__init__(daemon=True)
        self.backend, self.every, self.samples, self.stop = backend, every, [], threading.Event()

    def run(self):
        while not self.stop.is_set():
            try:
                self.samples.append((time.time(), self.backend.vram()))
            except Exception:
                pass
            self.stop.wait(self.every)

    def floor(self, t0, t1):
        mins = {}
        for t, v in list(self.samples):
            if t0 <= t <= t1:
                for i, f in v.items():
                    mins[i] = min(mins.get(i, 1 << 30), f)
        return mins or None


# ------------------------------------------------------------------------------------------ phases
def tool_cmd(step, base, tools_dir):
    spec = PHASES.get(step) or PRIME_STEPS[step]
    uv = ["uv", "run", "-q", "--with", "tokenizers==0.22.2", "python"]
    if spec["tool"] == "six_streams":
        return uv + ["six_streams.py", "--seed", str(PRIME_SEED), "--input", str(PRIME_INPUT), "--output", "128",
                     "--rounds", "1", "--base", base]
    if spec["tool"] == "needle_hash":
        return ["python3", "needle_hash.py", "--base", base]
    if spec["tool"] == "app_build":
        return ["python3", "app_build.py", "--clients", str(spec["clients"]), *spec.get("args", []), "--base", base]
    if spec["tool"] == "long_decode":
        return uv + ["long_decode.py", "--histories", str(HIST), "--clients", str(spec["clients"]),
                     "--output", str(OUTPUT), "--rounds", str(spec["rounds"]), "--base", base]
    return ["python3", "edit_scaling.py", "--clients", str(spec["clients"]), "--waves", str(spec["waves"]),
            "--vary", str(spec["vary"]), "--base", base]


class ToolPhases:
    def __init__(self, base, tools_dir):
        self.base, self.tools_dir = base, Path(tools_dir)

    def run(self, step, out, err):
        with open(out, "w") as o, open(err, "w") as e:
            return subprocess.run(tool_cmd(step, self.base, self.tools_dir), cwd=self.tools_dir, stdout=o,
                                  stderr=e).returncode


class MockPhases:
    """Asks the mock engine to simulate a step; it returns the records the real tool would print."""

    def __init__(self, engine):
        self.engine = engine

    def run(self, step, out, err):
        spec = PHASES.get(step) or PRIME_STEPS[step]
        st, r = self.engine.req("POST", "/mock/run", dict(step=step, **{k: v for k, v in spec.items() if k != "tool"}))
        Path(err).write_text("" if st == 200 else json.dumps(r))
        if st != 200:
            return 1
        Path(out).write_text("".join(json.dumps(x) + "\n" for x in r["records"]))
        return int(r.get("rc", 0))


# --------------------------------------------------------------------------------------------- run
class Session:
    def __init__(self, a, engine, backend, phases_runner):
        self.a, self.engine, self.backend, self.ph = a, engine, backend, phases_runner
        self.out = Path(a.out)
        self.plan = json.loads(Path(a.plan).read_text())
        self.hang = Path(a.hang_file) if a.hang_file else None
        self.log = self.out / "runner.log"
        self.sampler = VramSampler(backend, 0.2 if a.backend == "mock" else 2.0)
        self.app_refs: dict[str, Any] = {}  # phase -> {task: sha256} from its prime pass (prime-app, prime-app-short)

    def note(self, msg):
        line = f"{datetime.now().astimezone().isoformat(timespec='seconds')} {msg}"
        print(line, flush=True)
        with open(self.log, "a") as f:
            f.write(line + "\n")

    def check_fault(self, since, xid0, where):
        reasons = []
        if self.hang and self.hang.exists():
            reasons.append(f"hang watchdog fired ({self.hang})")
        if not self.backend.running():
            reasons.append("engine container is not running")
        x = self.backend.xid_count()
        if x != xid0:
            reasons.append(f"Xid count {xid0} -> {x}")
        log = self.backend.logs_since(since)
        fatal, _ = fault_scan(log)
        if fatal:
            reasons.append(f"{len(fatal)} fatal log line(s), first: {fatal[0][:200]}")
        sticky = [l for l in log.splitlines() if STICKY.search(l)]
        if sticky:
            reasons.append(f"process-wide fallback engaged (later arms not comparable): {sticky[0][:200]}")
        if reasons:
            raise Fault(f"{where}: " + "; ".join(reasons))
        return x

    def step(self, name, step, prefix, since, xid0):
        out, err = self.out / f"{prefix}{step}.jsonl", self.out / f"{prefix}{step}.err"
        m0 = self.engine.metrics()
        timed = self.a.backend == "docker" and name != "prime" and step not in UNTIMED_PHASES
        with ww_measure.window(f"{name}:{step}", enabled=timed):
            t0 = time.time()
            rc = self.ph.run(step, out, err)
            t1 = time.time()
        m1 = self.engine.metrics()
        (self.out / f"{prefix}metrics-{step}.json").write_text(json.dumps(m1))
        self.check_fault(since, xid0, f"{name} {step}")
        if rc != 0:
            raise Fault(f"{name} {step}: client exited {rc} (see {err})")
        return jsonl(out), metrics_delta(m0, m1), m0, m1, t0, t1

    def prime(self, boot_flags, xid0):
        res, since = {}, time.time()
        steps = ["prime"]
        if {"c6", "c1"} & set(self.plan["phases"]):
            steps.append("prime-coding")
        if "25k" in self.plan["phases"]:
            steps.append("prime-25k")
        steps += [f"prime-{p}" for p in APP_PHASES if p in self.plan["phases"]]
        for s in steps:
            recs, d, _, _, t0, t1 = self.step("prime", s, "", since, xid0)
            r = dict(wall_s=round(t1 - t0, 1), prefix_reused_tokens=d.get("prefix_reused_tokens"),
                     requests_started=d.get("requests_started"))
            if s == "prime":
                rows = recs[0]["rows"] if recs and "rows" in recs[0] else []
                r["hashes"] = [x["sha256"][:8] for x in rows]
                if REFS.get("record"):  # record mode: this pass is the reference
                    REFS["prime"] = r["hashes"]
                    REFS["recorded"].append("prime")
                    r["hashes_ok"] = len(r["hashes"]) == 6
                else:
                    r["hashes_ok"] = r["hashes"] == PRIME_REF
                r["restored"] = bool(r["prefix_reused_tokens"]) and r["prefix_reused_tokens"] >= 0.9 * 6 * (PRIME_INPUT - 64)
            elif s == "prime-coding":
                if REFS["a1"] is None:  # turn1 record mode: this pass is the reference (every wave must agree)
                    waves = [x for x in recs if "rows" in x and "aggregate_decode_tok_s" in x]
                    rows = [[y["sha256"][:8] for y in x["rows"]] for x in waves]
                    if rows and all(len(w) == 6 and w == rows[0] for w in rows):
                        REFS["a1"] = rows[0]
                        REFS["recorded"].append("a1")
                        r["recorded_a1"] = rows[0]
                        r["equal_flag_off"] = [a == b for a, b in zip(rows[0], A1)]
                    r["hashes_ok"], r["hashes"] = REFS["a1"] is not None, f"recorded {rows[0] if rows else []}"
                else:
                    h = coding_hashes(recs, 6)
                    r["hashes_ok"], r["hashes"] = h["ok"], f"{h['good']}/{h['total']}"
            elif s[len("prime-"):] in APP_PHASES:
                # the app fixture has no frozen reference yet: this pass (boot values) is the session's reference
                ref = {app_build.job_name(x): x["sha256"] for x in recs if "task" in x and "sha256" in x}
                self.app_refs[s[len("prime-"):]] = ref
                r["hashes_ok"], r["hashes"] = bool(ref), ref
            else:
                ref = ref25()
                good = sum(1 for x in recs if "shared_tok_s" in x and x["wave"] in ref and sig25(x) == sig25(ref[x["wave"]]))
                n = sum(1 for x in recs if "shared_tok_s" in x)
                r["hashes_ok"], r["hashes"] = bool(n) and good == n, f"{good}/{n}"
                if (REFS.get("record") or (REFS["set"] == "turn1" and REF25_TURN1 is None)) and n and good != n:
                    # turn1 record mode: the flag-off 25k reference does not hold; this pass becomes the reference
                    REFS["ref25"] = {x["wave"]: x for x in recs if "shared_tok_s" in x}
                    REFS["recorded"].append("25k")
                    r["hashes_ok"], r["hashes"] = True, f"recorded ({good}/{n} equal to {REF25.name})"
            res[s] = r
            self.note(f"prime {s}: {r['wall_s']} s, hashes {'ok' if r['hashes_ok'] else 'DIFF'}"
                      f", prefix_reused_tokens={r['prefix_reused_tokens']}")
            if not r["hashes_ok"]:
                raise Fault(f"prime {s}: hashes differ from the reference ({r['hashes']})")
        res["total_s"] = round(sum(v["wall_s"] for v in res.values()), 1)
        res["kind"] = self.a.prime
        res["restored"] = res["prime"].get("restored")
        return res

    def arm(self, arm, boot_flags, last_gen):
        prefix = f"{arm['name']}/"
        (self.out / arm["name"]).mkdir(exist_ok=True)
        xid0 = self.backend.xid_count()
        t_arm = time.time()
        drain(self.engine)
        ap = apply_arm(self.engine, arm, boot_flags, drain_fn=lambda: drain(self.engine))
        gen = ap["generation"]
        if last_gen is not None and gen is not None and gen < last_gen:
            raise ArmError(f"{arm['name']}: generation went backwards {last_gen} -> {gen}")
        drain(self.engine)
        before = self.engine.metrics()
        (self.out / f"{prefix}metrics-before.json").write_text(json.dumps(before))
        rec: dict[str, Any] = dict(name=arm["name"], control=arm["control"], set=arm["set"], generation=gen,
                   effective_changed={k: v for k, v in ap["effective"].items() if boot_flags.get(k) != v},
                   start=datetime.fromtimestamp(t_arm).astimezone().isoformat(timespec="seconds"),
                   xid_before=xid0, phases={}, faults=[])
        phases = arm.get("phases") or self.plan["phases"]
        rec["phases_run"] = phases
        self.note(f"arm {arm['name']}: generation {gen}, set {json.dumps(arm['set'])}"
                  + (f", phases {','.join(phases)} (arm-scoped)" if arm.get("phases") else ""))
        for p in phases:
            recs, d, m0, m1, t0, t1 = self.step(arm["name"], p, prefix, t_arm, xid0)
            for m in (m0, m1):
                g = m.get("runtime_flags_generation")
                if g is not None and gen is not None and g != gen:
                    raise ArmError(f"{arm['name']} {p}: runtime_flags_generation {g} != arm generation {gen}")
            log = self.backend.logs_since(t0)
            rec["phases"][p] = phase_summary(p, recs, d, log, t0, t1, self.sampler.floor(t0, t1),
                                             ref=self.app_refs.get(p) if p in APP_PHASES else None)
            ps = rec["phases"][p]
            self.note(f"  {p}: {ps['seconds']} s, hashes {ps['hashes']['good']}/{ps['hashes']['total']}"
                      + "".join(f", {k}={ps[k]}" for k in ("step_ms", "forward_ms", "tok_s", "tokens_per_step", "fills")
                                if ps.get(k) is not None))
        after = self.engine.metrics()
        (self.out / f"{prefix}metrics-after.json").write_text(json.dumps(after))
        rec["delta"] = metrics_delta(before, after)
        rec["runtime_flags"] = after.get("runtime_flags")
        rec["xid_after"] = self.backend.xid_count()
        log = self.backend.logs_since(t_arm)
        fatal, recov = fault_scan(log)
        rec["fatal_lines"], rec["recovery_lines"] = len(fatal), len(recov)
        rec["recovery_samples"] = recov[:3]
        # an app hash difference fails the app phase only (its tok/s leaves the verdict); c1/c6/25k/needle verdicts
        # stay valid. Any other phase's difference invalidates the arm.
        rec["hashes_ok"] = all(v["hashes"]["ok"] for p, v in rec["phases"].items()
                               if p not in APP_PHASES or p in STRICT_APP_PHASES)
        app = [v["hashes"]["ok"] for p, v in rec["phases"].items() if p in APP_PHASES and p not in STRICT_APP_PHASES]
        rec["app_hashes_ok"] = all(app) if app else None
        rec["ok"] = rec["hashes_ok"] and not fatal and rec["xid_after"] == xid0
        rec["metrics"] = arm_metrics(rec)
        rec["end"] = datetime.now().astimezone().isoformat(timespec="seconds")
        rec["seconds"] = round(time.time() - t_arm, 1)
        return rec

    def run(self):
        self.sampler.start()
        try:
            return self._run()
        finally:
            self.sampler.stop.set()

    def _run(self):
        f = self.engine.flags()
        boot = {k: v for k, v in f["flags"].items() if v not in ("", None)}
        sw = set(f.get("switchable") or [])
        warm = [a for a in self.plan["arms"] if not a["gate"]]
        bad = {a["name"]: sorted(set(a["set"]) - sw) for a in warm if set(a["set"]) - sw}
        meta = dict(start=datetime.now().astimezone().isoformat(timespec="seconds"), image=ww_env.get("WW_IMAGE"),
                    image_id=os.environ.get("IMAGE_ID"), boot_s=os.environ.get("BOOT_S"), prime=self.a.prime,
                    prefix_dir=self.a.prefix_dir, prefix_kv_before=os.environ.get("PREFIX_KV_BEFORE"),
                    phases=self.plan["phases"], boot_flags=boot, switchable=sorted(sw),
                    boot_generation=f.get("generation"), backend=self.a.backend, base=self.a.base,
                    session_env=os.environ.get("SESSION_ENV"))
        (self.out / "session.json").write_text(json.dumps(meta, indent=1))
        if bad:
            raise ArmError("flags not switchable at runtime (run them cold: GATE:/a cold bracket): "
                           + "; ".join(f"{k}: {', '.join(v)}" for k, v in bad.items()))
        # Baseline from before the boot (warm_bracket.sh exports XID_BEFORE), so an Xid during boot is a fault too;
        # the whole log since boot is scanned once.
        xb = os.environ.get("XID_BEFORE", "")
        xid0 = self.check_fault(0.0, int(xb) if xb.isdigit() else self.backend.xid_count(), "before prime")
        self.note(f"session start: {len(warm)} warm arms, phases {','.join(self.plan['phases'])}, prime {self.a.prime}")
        meta["ref_set"] = select_refs(boot)
        if meta["ref_set"] != "flag-off":
            self.note(f"reference set {meta['ref_set']} (WW_PREFIX_TURN_STEPS on)"
                      + ("; A1 record mode: the prime-coding pass becomes the reference" if REFS["a1"] is None else ""))
        meta["prime_result"] = self.prime(boot, xid0)
        meta["refs"] = dict(set=REFS["set"], a1=REFS["a1"], recorded=REFS["recorded"], record=REFS.get("record"),
                            prime=REFS.get("prime"),
                            ref25=None if REFS["ref25"] is None else
                            {str(w): sig25(x) for w, x in REFS["ref25"].items()})
        (self.out / "session.json").write_text(json.dumps(meta, indent=1))
        last = f.get("generation")
        arms_path = self.out / "arms.jsonl"
        for arm in warm:
            rec = self.arm(arm, boot, last)
            last = rec["generation"]
            with open(arms_path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            if not rec["hashes_ok"]:
                self.note(f"arm {arm['name']}: hashes differ from the reference (arm marked invalid, session continues)")
            elif rec.get("app_hashes_ok") is False:
                self.note(f"arm {arm['name']}: app hashes differ from the session's prime-app pass (app phase failed, "
                          "excluded from the verdict; other phases kept)")
        post_flags(self.engine, "/admin/flags/reset", {}, drain_fn=lambda: drain(self.engine))
        meta["end"] = datetime.now().astimezone().isoformat(timespec="seconds")
        (self.out / "session.json").write_text(json.dumps(meta, indent=1))
        return 0


def key_from_env(base=None):
    """The bearer token, resolved as lib.sh load_key (tools/ww_env.py client_key): "" for an open server."""
    return ww_env.client_key(base)


def cmd_run(a):
    engine = Engine(a.base, key_from_env(a.base))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.backend == "mock":
        backend, runner = MockBackend(a.log_file, out / "mock.xid", engine), MockPhases(engine)
    else:
        backend, runner = DockerBackend(), ToolPhases(a.base, a.tools_dir)
    s = Session(a, engine, backend, runner)
    try:
        return s.run()
    except Fault as e:
        s.note(f"FAULT {e}")
        (out / "FAULT").write_text(str(e) + "\n")
        return 3
    except ArmError as e:
        s.note(f"ARM ERROR {e}")
        (out / "ARM-ERROR").write_text(str(e) + "\n")
        return 4
    except OSError as e:   # URLError, connection refused/reset, timeouts: the engine went away mid-session
        s.note(f"FAULT engine unreachable: {e!r}")
        (out / "FAULT").write_text(f"engine unreachable: {e!r}\n")
        return 3
    except Exception:
        tb = traceback.format_exc()
        s.note(f"CRASH {tb.strip().splitlines()[-1]}")
        (out / "CRASH").write_text(tb)
        return 5


# ------------------------------------------------------------------------------------------ report
def fmt(x, w=8, d=2):
    if x is None:
        return "-".rjust(w)
    return (f"{x:.{d}f}" if isinstance(x, float) else str(x)).rjust(w)


def report(out, gate=True, wt=None, image=None):
    out = Path(out)
    meta = json.loads((out / "session.json").read_text()) if (out / "session.json").exists() else {}
    plan = json.loads((out / "plan.json").read_text()) if (out / "plan.json").exists() else {"arms": []}
    arms = jsonl(out / "arms.jsonl")
    v = bracket(arms)
    sp = control_spread(arms)
    for x in v.values():
        # a win smaller than the controls' own spread is not distinguishable from noise: flagged, still listed
        if x.get("beats_both"):
            x["beats_outside_spread"] = any(
                m and m["beats_both"] and (k not in sp or abs(m["delta_pct"] or 0) > sp[k]["spread_pct"])
                for k, m in x["metrics"].items())
    lines = [f"warm bracket {out.name}: image {meta.get('image')} prime {meta.get('prime')} "
             f"({(meta.get('prime_result') or {}).get('total_s')} s, restored={(meta.get('prime_result') or {}).get('restored')})"
             f" boot {meta.get('boot_s')} s",
             f"{'arm':<10}{'gen':>5}{'C1 ms':>9}{'C6 fwd':>9}{'C6 step':>9}{'25k t/s':>9}{'C1 t/st':>9}"
             f"{'C6 r/st':>9}{'fills c6':>9}{'hashes':>8}{'xid':>5}  verdict"]
    app = any("app" in a.get("phases", {}) for a in arms)
    if app:  # app phase: decode tok/s, accepted drafts per drafted step, thinking share, app hash identity
        lines[1] = lines[1].replace("  verdict", f"{'app t/s':>9}{'app a/st':>9}{'think%':>8}{'app ref':>12}  verdict")
    plan1 = any("plan1" in a.get("phases", {}) for a in arms)
    if plan1:  # the one-task planning identity fixture of runtime arms
        lines[1] = lines[1].replace("  verdict", f"{'plan1 t/s':>10}  verdict")
    for a in arms:
        m = a["metrics"]
        vv = v.get(a["name"], {})
        verdict = "control" if a["control"] else vv.get("verdict", "")
        if vv.get("beats_outside_spread") is False:
            verdict += " (within control spread)"
        if m.get("app_failed"):
            verdict += " (app phase failed: hash diff vs session ref, excluded)"
        if not a["control"] and vv.get("metrics"):
            verdict += "  [" + " ".join(f"{k}:{x['delta_pct']:+.1f}%" for k, x in vv["metrics"].items() if x) + "]"
        lines.append(f"{a['name']:<10}{fmt(a.get('generation'), 5)}{fmt(m.get('c1_step_ms'), 9)}"
                     f"{fmt(m.get('c6_forward_ms'), 9)}{fmt(m.get('c6_step_ms'), 9)}{fmt(m.get('k25_tok_s'), 9, 1)}"
                     f"{fmt(m.get('c1_tokens_per_step'), 9)}{fmt(m.get('c6_rows_per_step'), 9, 1)}"
                     f"{fmt((m.get('fills') or {}).get('c6'), 9)}{('ok' if a.get('hashes_ok') else 'DIFF'):>8}"
                     f"{fmt(a.get('xid_after', 0) - a.get('xid_before', 0), 5)}"
                     + (f"{fmt(m.get('app_tok_s'), 9, 1)}{fmt(m.get('app_accepted_per_step'), 9)}"
                        f"{fmt(None if m.get('app_thinking_share') is None else 100 * m['app_thinking_share'], 8, 1)}"
                        f"{app_identity(a):>12}" if app else "")
                     + (fmt(m.get("plan1_tok_s"), 10, 1) if plan1 else "") + f"  {verdict}")
    for a in arms:
        lines.extend(probe_lines(a))
        lines.extend(tree_lines(a))
    src = {a["metrics"].get("c6_forward_src") for a in arms} - {None}
    if src == {"log"}:
        lines.append("C6 forward ms from step-timing log lines (256-step windows can straddle arms): verdicts use C6 step ms")
    if sp:
        lines.append("control spread: " + ", ".join(f"{k} {x['spread_pct']}%" for k, x in sp.items()))
    for f in ("FAULT", "ARM-ERROR", "CRASH"):
        if (out / f).exists():
            lines.append(f"{f}: {(out / f).read_text().strip()}")
    winners = [n for n, x in v.items() if x.get("beats_both")]
    gates = [a for a in plan["arms"] if a.get("gate")]
    summary: dict[str, Any] = dict(session=meta, arms=arms, verdicts=v, control_spread=sp, winners=winners,
                   gate_arms=[a["name"] for a in gates])
    script, gl = None, []
    if gate and (winners or gates):
        sets = {a["name"]: a["set"] for a in plan["arms"]}
        gl = [(f"G{a['name']}", a["set"]) for a in gates] + [(f"G{n}", sets[n]) for n in winners]
        # arm.sh exports VAR= and override.yml reads ${VAR:-default}: an empty value would boot the production value
        unsettable = [n for n, st in gl if any(x == "" for x in st.values())]
        if unsettable:
            lines.append(f"not in the cold gate (they unset a flag, which arm.sh/override.yml cannot express): "
                         f"{', '.join(unsettable)}; run them by hand with an explicit off value")
        gl = [(n, st) for n, st in gl if n not in unsettable]
    if gate and gl:
        script = out / "gate_cmds.sh"
        script.write_text(gate_script(out, gl, image or meta.get("image") or "<WW_IMAGE>", wt or str(REPO)))
        script.chmod(0o755)
        lines.append(f"cold nsys gate for {', '.join(n for n, _ in gl)}: run `env -u SHELLOPTS bash {script}` "
                     "(not started; one profiled boot per arm, production restored at the end)")
    summary["gate_script"] = str(script) if script else None
    text = "\n".join(lines)
    (out / "bracket.txt").write_text(text + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return text, summary


def app_identity(arm):
    """App hash identity against the session's own prime-app pass (no frozen reference exists yet)."""
    h = (arm.get("phases", {}).get("app") or {}).get("hashes")
    return "-" if not h else "session ok" if h["ok"] else f"session {h['good']}/{h['total']}"


def gate_script(out, arms, image, wt, template=GATE_TEMPLATE):
    """Cold nsys gate session for the given (label, flags) arms, bracketed by controls, reusing the r75 gate flow
    (arm.sh kind gate: WW_NVTX=1, nsys-light.yml, cold 404k prime, 6 s C6 / 2.5 s C1 / 3 s 25k captures)."""
    out = Path(out).resolve()
    # under <wt>/benchmarks/results/agents: check.py reads its 25k reference from ../e0-e2-20261205
    g = Path(wt) / "benchmarks" / "results" / "agents" / f"{out.name}-gate"
    tmp = f"/tmp/{out.name}-gate"
    c = f"WT={wt},WW_IMAGE={image},WW_STEP_TIMING=1," + ",".join(f"{k}={v}" for k, v in IDENTITY_PINS.items())
    k = "CHECK=--off,CHECK=--arena2"
    specs = [f"GC:gate,{c},{k}"] + [f"{n}:gate,{c},{','.join(f'{a}={b}' for a, b in s.items())},{k}" for n, s in arms] \
        + [f"GCC:gate,{c},{k}"]
    labels = " ".join(["GC"] + [n for n, _ in arms] + ["GCC"])
    files = "session.sh arm.sh watchdog.sh check.py nsys-light.yml core-compose.yml analyze_gate.sh cmp_gate.sh"
    return f"""#!/bin/bash
# Cold nsys gate for warm-bracket session {out.name} (generated {datetime.now().astimezone().isoformat(timespec='seconds')}).
# The r75 template files are historical (legacy flag prefix): the copies are converted with tools/env_rename.py.
# Tracing needs a profiled boot per arm, so these do NOT run warm. Reuses the r75 gate flow ({template.name}:
# arm.sh kind gate, WW_NVTX=1, nsys-light.yml, fresh prefix tier, cold 404k prime, C6/C1/25k light captures).
# One GPU job at a time; session.sh stops production first and restores it at the end.
# Run: env -u SHELLOPTS bash {out}/gate_cmds.sh
T={shlex.quote(str(template))}
G={shlex.quote(str(g))}
N={shlex.quote(tmp)}
R={shlex.quote(str(Path(wt) / "tools" / "env_rename.py"))}
set -o pipefail
[ -f "$R" ] || {{ echo "missing $R: WT={wt} predates the WW_* env prefix (run that checkout's own gate flow)" >&2; exit 1; }}
# a WT with the white-whale compose service (rename note, stage 2) also needs the copies' service names renamed
S=; grep -q '^  white-whale:' {shlex.quote(str(Path(wt) / "compose.yml"))} && S=--services
mkdir -p "$G" "$N/nsys" "$N/cores" || exit 1
for f in {files}; do
    [ -e "$T/$f" ] || {{ echo "missing $T/$f" >&2; exit 1; }}
    sed -e "s#/[^ \\"=]*/benchmarks/results/agents/{template.name}#$G#g" -e "s#/tmp/r75#$N#g" \\
        -e "s#/tmp/ds4-r75#{wt}#g" "$T/$f" | python3 -I "$R" $S - > "$G/$f" && [ -s "$G/$f" ] \\
        || {{ echo "converting $T/$f failed" >&2; exit 1; }}
done
echo "$(date -Is) gate session start xid=$(journalctl -k -b 2>/dev/null | grep -ci xid)" >> "$G/runner.log"
env -u SHELLOPTS bash "$G/session.sh" \\
{(' \\' + chr(10)).join(f'  {shlex.quote(s)}' for s in specs)}

echo "next: env -u SHELLOPTS bash $G/analyze_gate.sh {labels}"
echo "      env -u SHELLOPTS bash $G/cmp_gate.sh GC <arm>   (per arm; GCC is the closing control)"
"""


# ------------------------------------------------------------------------------------------ dry run
def curl(method, base, path, body=None):
    # the key comes from the header file (tools/ww_env.sh auth_header_file), never from the command line
    c = f"curl -s -m 30 -X {method} ${{AUTH_HDR:+-H @\"$AUTH_HDR\"}}"
    if body is not None:
        c += f" -H 'Content-Type: application/json' -d {shlex.quote(json.dumps(body))}"
    return c + f" {base}{path}"


def dry_run(plan, a):
    base = a.base
    P = print
    warm = [x for x in plan["arms"] if not x["gate"]]
    gates = [x for x in plan["arms"] if x["gate"]]
    P("== warm bracket dry run (nothing is started, stopped or sent)")
    P(f"image        {a.image or '<WW_IMAGE unset>'}")
    P(f"output       {a.out}")
    P(f"phases       {','.join(plan['phases'])}")
    P(f"prime        {a.prime}: prefix tier {a.prefix_dir}"
      + (" (kept across sessions; restores stored 404k prompts)" if a.prime == "warm" else " (emptied before boot)"))
    P(f"boot env     production.env + {a.session_env}")
    P(f"boot         {a.compose}")
    P("safety       refuse if production is up (unless STOP_PRODUCTION=1), if the harness engine (white-whale-bench) already runs, if another")
    P("             process holds the GPU lock or the WW_GPUS cards (default 1,2); trap restores production on exit; hang watchdog beside the boot")
    P("\n== prime (once)")
    steps = ["prime"] + (["prime-coding"] if {"c6", "c1"} & set(plan["phases"]) else []) \
        + (["prime-25k"] if "25k" in plan["phases"] else []) + [f"prime-{p}" for p in APP_PHASES if p in plan["phases"]]
    for s in steps:
        P(f"  {s:<13} (cd tools && {shlex.join(tool_cmd(s, base, 'tools'))})")
    env = dict(x.split("=", 1) for x in (a.session_env or "").split() if "=" in x)
    a1 = "A1_TURN1 (turn-step set)" if env.get("WW_PREFIX_TURN_STEPS", "0") not in ("", "0") else "A1"
    P(f"  check: prime hashes == {PRIME_REF}; coding rows == {a1}; 25k signatures == {REF25.name}")
    if "needle" in plan["phases"]:
        P(f"  needle phase: (content, reasoning) hashes per depth == {NEEDLE_REF}")
    for p in APP_PHASES:
        if p in plan["phases"]:
            P(f"  {p} phase: per-task output hashes == the prime-{p} pass (no frozen reference yet)")
    P("\n== arms")
    P(f"  each arm: drain -> {curl('POST', base, '/admin/flags/reset', {})}")
    for x in warm:
        P(f"\n-- {x['name']} ({'control' if x['control'] else 'arm'})")
        if x["set"]:
            P(f"  {curl('POST', base, '/admin/flags', {'set': x['set']})}")
        P(f"  verify: {curl('GET', base, '/admin/flags')}  -> flags == boot"
          + (" + " + ", ".join(f"{k}={v!r}" if v else f"{k} unset" for k, v in x["set"].items()) if x["set"] else ""))
        P(f"  drain; snapshot {curl('GET', base, '/metrics')}")
        for p in x.get("phases") or plan["phases"]:
            P(f"  {p:<4} (cd tools && {shlex.join(tool_cmd(p, base, 'tools'))}); snapshot /metrics")
        if not x["control"]:
            pr, nx = neighbours(warm, x["name"])
            P(f"  bracket: previous control {pr}, next control {nx}")
    if gates:
        P("\n== gate arms (cold, NOT run here; emitted into gate_cmds.sh by the report)")
        for x in gates:
            P(f"  G{x['name']}: {','.join(f'{k}={v}' for k, v in x['set'].items())}")
    for w in plan["warnings"]:
        P(f"WARNING {w}")
    pk = "warm" if a.prime == "warm" else "cold"
    pt = sum(EST[s][pk] if isinstance(EST[s], dict) else EST[s] for s in steps)
    times = [EST["flip"] + sum(EST[p] for p in (x.get("phases") or plan["phases"])) for x in warm]
    at = mean(times) if times else 0
    P(f"\nestimate     boot ~{EST['boot'] // 60 + 1} min + prime ~{pt / 60:.0f} min ({pk}; a warm tier that is still"
      f" empty primes cold) + {len(warm)} arms (incl. controls) x ~{at / 60:.1f} min = ~{(EST['boot'] + pt + sum(times)) / 60:.0f} min"
      f" (cold-boot brackets: ~10 min per arm)")


# ----------------------------------------------------------------------------------------------- cli
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--phases", default=os.environ.get("PHASES", "c6,c1,25k"))
    p.add_argument("arms", nargs="+")
    d = sub.add_parser("dry-run")
    for x in ("plan", "out", "image", "prefix_dir", "compose", "session_env"):
        d.add_argument("--" + x.replace("_", "-"), default="")
    d.add_argument("--prime", choices=("warm", "cold"), default="warm")
    d.add_argument("--base", default=ww_env.base_url())
    r = sub.add_parser("run")
    r.add_argument("--plan", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--base", default=ww_env.base_url())
    r.add_argument("--backend", choices=("docker", "mock"), default="docker")
    r.add_argument("--prime", choices=("warm", "cold"), default="warm")
    r.add_argument("--prefix-dir", default="")
    r.add_argument("--hang-file", default="")
    r.add_argument("--log-file", default="", help="mock backend: the engine log file")
    r.add_argument("--tools-dir", default=str(REPO / "tools"))
    fp = sub.add_parser("flip")
    fp.add_argument("--base", default=ww_env.base_url())
    fp.add_argument("arm")
    rp = sub.add_parser("report")
    rp.add_argument("--out", required=True)
    rp.add_argument("--wt", default=None)
    rp.add_argument("--image", default=None)
    rp.add_argument("--no-gate", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        try:
            plan = parse_plan(a.arms, a.phases)
        except PlanError as e:
            print(f"plan error: {e}", file=sys.stderr)
            return 2
        for x in plan["arms"]:
            kind = "control" if x["control"] else "gate (cold)" if x["gate"] else "arm"
            print(f"  {x['name']:<10} {kind:<12} {json.dumps(x['set'])}"
                  + (f"  phases {'+'.join(x['phases'])}" if x.get("phases") else ""), file=sys.stderr)
        for w in plan["warnings"]:
            print(f"WARNING {w}", file=sys.stderr)
        print(json.dumps(plan, indent=1))
        return 0
    if a.cmd == "flip":
        try:
            print(json.dumps(flip(Engine(a.base, key_from_env(a.base)), a.arm)))
        except (PlanError, ArmError) as e:
            print(f"flip: {e}", file=sys.stderr)
            return 2
        return 0
    if a.cmd == "dry-run":
        dry_run(json.loads(sys.stdin.read() if a.plan == "-" else Path(a.plan).read_text()), a)
        return 0
    if a.cmd == "run":
        return cmd_run(a)
    text, _ = report(a.out, gate=not a.no_gate, wt=a.wt, image=a.image)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
