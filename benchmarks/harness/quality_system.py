#!/usr/bin/env python3
"""Run the sandboxed quality probe (GSM8K + HumanEval, `QUALITY_PROBE`) with a system message in front of every
request: the probe itself sends a lone user message and has no system option, so this wrapper loads it as a module
and rewrites each chat-completions body it posts (nothing else changes: prompts, seeds, scoring, output files).

  QUALITY_THINK_STYLE=terse python3 quality_system.py /path/to/quality_probe_sandboxed.py   (env as the probe)
  python3 quality_system.py --system 'text' /path/to/probe.py

The style text comes from tools/think_styles.py (the one place it lives); --system overrides it. With neither (or
style none) the probe runs unchanged. benchmarks/harness/quality.sh calls this when QUALITY_THINK_STYLE is set.
"""
import argparse
import importlib.util
import json
import os
import sys
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import think_styles  # noqa: E402


def with_system(data: bytes | None, system: str) -> bytes | None:
    """A chat-completions JSON body with `system` as a leading system message (unchanged when `system` is empty,
    the body is not JSON with a `messages` list, or it already starts with that exact system message)."""
    if not system or not data:
        return data
    try:
        body = json.loads(data)
    except ValueError:
        return data
    msgs = body.get("messages") if isinstance(body, dict) else None
    if not isinstance(msgs, list) or (msgs and msgs[0] == {"role": "system", "content": system}):
        return data
    body["messages"] = [{"role": "system", "content": system}, *msgs]
    return json.dumps(body).encode()


def install(system: str) -> None:
    """Patch urllib.request.Request (the probe's only HTTP client) to add the system message to every body."""
    base = urllib.request.Request

    class Request(base):  # type: ignore[misc,valid-type]
        def __init__(self, url, data=None, *a, **k):
            super().__init__(url, with_system(data, system), *a, **k)

    urllib.request.Request = Request  # type: ignore[misc]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", default=None, help="system message text (overrides QUALITY_THINK_STYLE)")
    ap.add_argument("probe", help="path to quality_probe_sandboxed.py")
    args = ap.parse_args(argv)
    style = os.environ.get("QUALITY_THINK_STYLE", think_styles.NONE) or think_styles.NONE
    if args.system is None and style not in think_styles.STYLES:
        ap.error(f"QUALITY_THINK_STYLE={style!r}: known styles {', '.join(think_styles.STYLES)}")
    system = args.system if args.system is not None else think_styles.text(style)
    install(system)
    print(f"quality_system: style {style if args.system is None else 'custom'}, system message "
          f"{len(system)} chars", flush=True)
    spec = importlib.util.spec_from_file_location("__main__", args.probe)
    assert spec and spec.loader, args.probe
    sys.argv = [args.probe]
    spec.loader.exec_module(importlib.util.module_from_spec(spec))  # runs the probe's __main__ block
    return 0


if __name__ == "__main__":
    sys.exit(main())
