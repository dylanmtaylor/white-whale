"""White Whale environment flags for the Python tools: `WW_*` names, legacy `DS4_*` as an alias.

The one place in the Python tooling that knows about the alias (src/env.rs is the Rust twin,
native/env_flag.cuh the native one, tools/ww_env.sh the bash one; docs/rename-white-whale-2026-12-09.md,
"Stage 1b"). `get("WW_X")` reads WW_X first and falls back to the deprecated DS4_X, logging
`env: DS4_X is deprecated, use WW_X` once per variable; when both are set and differ, WW_X wins and a
warning is logged once. `canonical_name` / `normalize` map flag names in arm specs and POST bodies.

Import from a script that may run under `python3 -I`:
    sys.path.insert(0, str(Path(__file__).resolve().parents[N] / "tools")); import ww_env
"""
import os
import sys

PREFIX = "WW_"
LEGACY_PREFIX = "DS4_"
_reported: set[str] = set()


def legacy_name(name: str) -> str | None:
    """WW_X -> DS4_X; None for names outside the prefix."""
    return LEGACY_PREFIX + name[len(PREFIX):] if name.startswith(PREFIX) and len(name) > len(PREFIX) else None


def canonical_name(name: str) -> str:
    """DS4_X -> WW_X; every other name unchanged."""
    return PREFIX + name[len(LEGACY_PREFIX):] if name.startswith(LEGACY_PREFIX) and len(name) > len(LEGACY_PREFIX) else name


def resolve(name: str, environ=None) -> tuple[str | None, str]:
    """(value, source); source is unset, canonical, legacy, both-same or both-differ."""
    env = os.environ if environ is None else environ
    value, legacy = env.get(name), None
    old = legacy_name(name)
    if old is not None:
        legacy = env.get(old)
    if legacy is None:
        return value, ("unset" if value is None else "canonical")
    if value is None:
        return legacy, "legacy"
    return value, ("both-same" if value == legacy else "both-differ")


def message(name: str, source: str) -> str | None:
    old = legacy_name(name)
    if old is None or source in ("unset", "canonical"):
        return None
    if source == "both-differ":
        return f"env: warning: {name} and {old} are both set and differ; using {name} ({old} is deprecated)"
    return f"env: {old} is deprecated, use {name}"


def report(name: str, source: str, stream=None) -> None:
    line = message(name, source)
    if line and name not in _reported:
        _reported.add(name)
        print(line, file=stream or sys.stderr)


def get(name: str, default=None, environ=None):
    """The value of a WW_* name with the legacy fallback (drop-in for os.environ.get)."""
    value, source = resolve(name, environ)
    report(name, source)
    return default if value is None else value


def normalize(assignments: dict) -> dict:
    """Map the keys of a flag assignment (an arm, a POST `set` body) to WW_* names, keeping order;
    a legacy key is reported once, and when both spellings are given the WW_* entry wins."""
    out: dict = {}
    for key, value in assignments.items():
        name = canonical_name(key)
        if name != key:
            report(name, "both-differ" if name in assignments and assignments[name] != value else "legacy")
            if name in assignments:
                continue
        out[name] = value
    return out
